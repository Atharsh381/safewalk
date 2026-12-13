"""
Experiments for the soft-event network Hawkes model (NOVELTY.md, C2).

STUDY A -- simulation (parameter truth known)
    True network Hawkes on the camera graph -> detector thinning + clutter from
    a held-out clip bank -> five fits on the SAME fired detections:
        oracle_labels   hard fit on exactly the detected REAL events
                        (best achievable without false positives; reference)
        hard, weighted, mixture_flat, mixture_prior   (see risk.soft_hawkes)
    Metrics per fit: parameter estimates (bias / RMSE vs generative truth AND
    vs oracle_labels), event classification of P(real) (mixture fits and the
    classifier alone), forecast hit-rate / PAI on the next window's TRUE events
    (including ones the detector missed), predictive log-likelihood of the next
    window's DETECTED REAL events (the target every fit is trained toward).

STUDY B -- real incident times and places + synthetic detector noise
    Real incidents near cameras are the true events; the detector model adds
    misses and clutter. No parameter truth exists, so the reference is a fit
    on the clean incidents. Forecasts are scored on later real incidents.

Report vs-oracle numbers as the primary measure of the false-positive
problem; vs-truth numbers mix in the missed-event bias that this model does
not address (see risk.soft_hawkes, KNOWN LIMITATIONS).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from ..risk.soft_hawkes import (
    FIT_MODES, DetectorSim, EventStream, HawkesParams, MarkModel,
    default_true_params, event_classification, expected_counts,
    fit_soft_hawkes, hit_rate, predictive_loglik, simulate_network_hawkes,
)

PARAMS = ("mu_total_per_day", "kappa", "omega_per_day", "sigma_m")


def _param_vec(p: HawkesParams) -> Dict[str, float]:
    d = p.to_dict()
    return {k: float(d[k]) for k in PARAMS}


def _fit_all(fit_stream: EventStream, D: np.ndarray, mark: MarkModel,
             max_iter: int, max_lag_days: float,
             fit_kwargs: Optional[Dict] = None) -> Dict[str, object]:
    kw = dict(fit_kwargs or {})
    fits: Dict[str, object] = {}
    if fit_stream.real is not None:
        fits["oracle_labels"] = fit_soft_hawkes(fit_stream.subset(fit_stream.real), D,
                                                "hard", max_iter=max_iter,
                                                max_lag_days=max_lag_days, **kw)
    for m in FIT_MODES:
        fits[m] = fit_soft_hawkes(fit_stream, D, m, mark=mark, max_iter=max_iter,
                                  max_lag_days=max_lag_days, **kw)
    return fits


def _score_fits(fits, fit_stream: EventStream, D: np.ndarray,
                target_all: EventStream, target_detected: Optional[EventStream],
                fractions=(0.1, 0.2)) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    H = target_all.T
    for name, f in fits.items():
        hist = fit_stream.subset(fit_stream.real) if name == "oracle_labels" else fit_stream
        row: Dict[str, object] = {"params": _param_vec(f.params), "n_iter": f.n_iter,
                                  "converged": f.converged}
        ec = expected_counts(f, hist, D, H)
        row["forecast"] = hit_rate(ec, target_all.cam, fractions)
        if target_detected is not None and target_detected.n:
            row["pred_loglik_detected_real"] = predictive_loglik(f, hist, target_detected, D)
        if name.startswith("mixture") and fit_stream.real is not None:
            row["event_classification"] = event_classification(f.r, fit_stream.real)
        out[name] = row
    # Non-Hawkes ranking baselines on the same fired detections.
    C = fit_stream.n_cameras
    out["count_persistence"] = {"forecast": hit_rate(
        np.bincount(fit_stream.cam, minlength=C).astype(float), target_all.cam, fractions)}
    out["soft_count"] = {"forecast": hit_rate(
        np.bincount(fit_stream.cam, fit_stream.p, minlength=C), target_all.cam, fractions)}
    if fit_stream.real is not None:
        out["classifier_only"] = {"event_classification":
                                  event_classification(fit_stream.p, fit_stream.real)}
    return out


def simulation_study(
    D: np.ndarray,
    detector: DetectorSim,
    mark: MarkModel,
    seeds: Sequence[int],
    clips_per_day: Sequence[float] = (2.0, 6.0),
    T_fit: float = 180.0,
    T_test: float = 30.0,
    true_params: Optional[Callable[[np.random.Generator], HawkesParams]] = None,
    max_iter: int = 300,
    max_lag_days: float = 7.0,
    fit_kwargs: Optional[Dict] = None,
) -> Dict[str, object]:
    """Study A. Returns per-run records and an aggregate table. `fit_kwargs`
    go to every fit (e.g. {"shrink_days": 1.0} for the sensitivity sweep)."""
    C = D.shape[0]
    runs: List[Dict] = []
    for cpd in clips_per_day:
        for seed in seeds:
            rng = np.random.default_rng(10_000 + seed)
            tp = (true_params(rng) if true_params is not None
                  else default_true_params(C, rng))
            truth = simulate_network_hawkes(tp, D, T_fit + T_test, rng)
            obs = detector.observe(truth, cpd, np.random.default_rng(20_000 + seed))
            fit_s = obs.window(0.0, T_fit)
            test_true = truth.window(T_fit, T_fit + T_test)
            test_obs = obs.window(T_fit, T_fit + T_test)
            test_det_real = test_obs.subset(test_obs.real)
            fits = _fit_all(fit_s, D, mark, max_iter, max_lag_days, fit_kwargs)
            scores = _score_fits(fits, fit_s, D, test_true, test_det_real)
            runs.append({"seed": seed, "clips_per_day": cpd,
                         "truth": _param_vec(tp), "n_true_fit": int(truth.window(0, T_fit).n),
                         "n_fired_fit": fit_s.n,
                         "real_share_fired": float(fit_s.real.mean()) if fit_s.n else float("nan"),
                         "scores": scores})
    return {"runs": runs, "aggregate": aggregate_simulation(runs)}


def aggregate_simulation(runs: List[Dict]) -> Dict[str, object]:
    agg: Dict[str, object] = {}
    for cpd in sorted({r["clips_per_day"] for r in runs}):
        rs = [r for r in runs if r["clips_per_day"] == cpd]
        table: Dict[str, Dict] = {}
        fit_names = [k for k in rs[0]["scores"] if "params" in rs[0]["scores"][k]]
        for name in fit_names:
            row: Dict[str, object] = {}
            for p in PARAMS:
                est = np.array([r["scores"][name]["params"][p] for r in rs])
                tru = np.array([r["truth"][p] for r in rs])
                ora = np.array([r["scores"]["oracle_labels"]["params"][p] for r in rs])
                row[p] = {"mean": float(est.mean()), "sd": float(est.std(ddof=1)) if len(est) > 1 else 0.0,
                          "bias_vs_truth": float((est - tru).mean()),
                          "rmse_vs_truth": float(np.sqrt(((est - tru) ** 2).mean())),
                          "bias_vs_oracle": float((est - ora).mean()),
                          "rmse_vs_oracle": float(np.sqrt(((est - ora) ** 2).mean()))}
            for key in ("hit@10", "pai@10", "hit@20", "pai@20"):
                v = [r["scores"][name]["forecast"][key] for r in rs]
                row[key] = float(np.nanmean(v))
            ll = [r["scores"][name].get("pred_loglik_detected_real", {}).get("per_event")
                  for r in rs]
            ll = [x for x in ll if x is not None]
            row["pred_loglik_per_event"] = float(np.mean(ll)) if ll else None
            ecs = [r["scores"][name].get("event_classification") for r in rs]
            ecs = [e for e in ecs if e]
            if ecs:
                row["event_auc"] = float(np.mean([e["auc"] for e in ecs]))
                row["event_brier"] = float(np.mean([e["brier"] for e in ecs]))
            row["converged_share"] = float(np.mean([r["scores"][name]["converged"] for r in rs]))
            table[name] = row
        for name in ("count_persistence", "soft_count"):
            table[name] = {key: float(np.nanmean([r["scores"][name]["forecast"][key] for r in rs]))
                           for key in ("hit@10", "pai@10", "hit@20", "pai@20")}
        cl = [r["scores"]["classifier_only"]["event_classification"] for r in rs]
        table["classifier_only"] = {"event_auc": float(np.mean([e["auc"] for e in cl])),
                                    "event_brier": float(np.mean([e["brier"] for e in cl]))}
        agg[f"clips_per_day={cpd}"] = {
            "n_seeds": len(rs),
            "mean_real_share_fired": float(np.mean([r["real_share_fired"] for r in rs])),
            "table": table,
            "paired_abs_error_vs_oracle": _paired_param_tests(rs),
        }
    return agg


def _paired_param_tests(rs: List[Dict]) -> Dict[str, Dict]:
    """Per-seed |error vs oracle| of mixture_prior against each baseline.
    With few seeds these tests have little power: report the effect sizes."""
    from .uncertainty_eval import paired_test

    out: Dict[str, Dict] = {}
    for base in ("hard", "weighted", "mixture_flat"):
        for p in ("mu_total_per_day", "kappa"):
            b = [abs(r["scores"][base]["params"][p] - r["scores"]["oracle_labels"]["params"][p])
                 for r in rs]
            q = [abs(r["scores"]["mixture_prior"]["params"][p]
                     - r["scores"]["oracle_labels"]["params"][p]) for r in rs]
            out[f"{p}:mixture_prior_vs_{base}"] = paired_test(b, q)
    return out


def real_incident_study(
    network, camera_ids: Sequence[str], D: np.ndarray, incidents,
    t_start: float, t_split: float, t_end: float,
    detector: DetectorSim, mark: MarkModel, seeds: Sequence[int],
    clips_per_day: Sequence[float] = (2.0, 6.0), radius_m: float = 60.0,
    max_iter: int = 300, max_lag_days: float = 7.0,
) -> Dict[str, object]:
    """Study B. Unix-second times; `incidents` are geo.crime_data records."""
    from ..risk.soft_hawkes import stream_from_incidents

    clean = stream_from_incidents(network, camera_ids, incidents, t_start, t_end, radius_m)
    T_fit = (t_split - t_start) / 86400.0
    T_all = (t_end - t_start) / 86400.0
    clean_fit = clean.window(0.0, T_fit)
    test_true = clean.window(T_fit, T_all)
    ref = fit_soft_hawkes(clean_fit, D, "hard", max_iter=max_iter, max_lag_days=max_lag_days)
    runs = []
    for cpd in clips_per_day:
        for seed in seeds:
            obs = detector.observe(clean, cpd, np.random.default_rng(30_000 + seed))
            fit_s = obs.window(0.0, T_fit)
            test_obs = obs.window(T_fit, T_all)
            fits = _fit_all(fit_s, D, mark, max_iter, max_lag_days)
            fits["clean_reference"] = ref
            sc = _score_fits({k: v for k, v in fits.items() if k != "clean_reference"},
                             fit_s, D, test_true, test_obs.subset(test_obs.real))
            sc["clean_reference"] = {"params": _param_vec(ref.params),
                                     "forecast": hit_rate(expected_counts(ref, clean_fit, D,
                                                                          test_true.T),
                                                          test_true.cam)}
            runs.append({"seed": seed, "clips_per_day": cpd, "n_clean_fit": clean_fit.n,
                         "n_fired_fit": fit_s.n, "scores": sc})
    return {"n_clean_events": clean.n, "n_test_events": test_true.n,
            "reference_params": _param_vec(ref.params), "runs": runs}
