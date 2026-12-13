"""
Decision-level ablation (NOVELTY.md, contribution C1).

QUESTION: when video-classifier output feeds a city risk map and a router,
what does each correction step buy AT THE DECISION, not just at the
classifier? Every cell below sees the same detections, the same network and
the same held-out real incidents; only the pipeline changes.

FACTORS (full factorial, 4 x 2 x 4 = 32 cells)
  evidence     raw               uncalibrated softmax, trusted as-is
               temperature       temperature-scaled softmax, trusted as-is
               confusion_train   + confusion-matrix inversion, VALIDATION prior
               confusion_deploy  + inversion with the DEPLOYMENT prior (proposed)
               (all four go through the same Dirichlet posterior and
               age-discounting, so the difference is the evidence only)
  structure    joint             camera-correlated Monte Carlo (proposed)
               independent       same per-edge marginals, draws decorrelated
  background   zero              unobserved = safe
               constant          unobserved = fixed Beta mean (0.08), no spread
               wide              unobserved = fixed wide Beta(0.8, 9.2), added on
                                 top of camera risk (the earlier PedSafe setting)
               empirical         unobserved = Beta fitted to OBSERVED cameras'
                                 risks, replaced by evidence where it exists
                                 (proposed; risk.field_variants)

WHY "empirical" IS THE REFERENCE: camera risk is a relative index (kappa is
auto-calibrated so the 85th-percentile camera scores ~0.63) while the fixed
background is an absolute 0.08. On the smoke benchmark this made watched
streets average ~0.41 against ~0.10 for unwatched ones under BOTH the
"uniform" and "coverage_weighted" formulas, whatever the cameras recorded --
the likely cause of the README's observation that recommended routes ran
mostly through unwatched streets. The empirical background removes the scale
mismatch at the cost of an exchangeability assumption (stated in
field_variants.empirical_background_beta).

BASELINES
  shortest         distance only
  camera_presence  "more cameras = safer" (risk.field_variants.CameraPresenceField)
  legacy           PedSafe's original engine (confidence x severity x decay,
                   Euclidean Gaussian, constant unobserved prior)

ROUTER (identical in every cell): candidates from an alpha x kappa grid plus
Yen k-shortest on the cell's field; pick the lowest CVaR within the detour
budget (routing.robust.lowest_cvar_within_detour). Baselines without sigma use
lowest expected exposure within the same budget.

METRICS
  map    AUC and PAI@10% (share of later incidents on the riskiest 10% of
         street length, divided by 0.10) of per-edge mean risk; Brier and ECE
         after a Platt map fitted on FIT-period incidents (risk is a relative
         index, so a monotone map is needed before scoring probabilities).
  route  realised severity-weighted incidents per km on the TEST period;
         detour %; route-interval coverage (q10-q90, nominal 80%, scale fitted
         on the first half of pairs); UNKNOWN rate (>= 50% unobserved);
         claimed-reduction rate; FALSE-CLAIM rate (claimed lower risk than the
         shortest route, realised strictly higher exposure); and the share of
         false claims on routes that are >= 50% unobserved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import RiskConfig, UncertaintyConfig
from ..detection.calibration import CalibrationArtifact, binary_ece
from ..geo.benchmark import Benchmark, project_latlng
from ..network.graph import RoadNetwork
from ..risk.field_variants import (
    CameraPresenceField, decorrelate, rebackground, retemper_detections,
)
from ..risk.network_field import KernelCache, build_network_risk_field
from ..risk.posterior import SensorModel
from ..risk.scoring import build_risk_field
from ..routing.dijkstra import alpha_sweep, safest_within_detour, shortest_path
from ..routing.robust import ScoredRoute, lowest_cvar_within_detour, risk_averse_candidates
from ..taxonomy import severity_of
from .uncertainty_eval import (
    fit_exposure_scale, holm, interval_coverage, paired_test,
    realised_exposure,
)

EVIDENCE = ("raw", "temperature", "confusion_train", "confusion_deploy")
STRUCTURES = ("joint", "independent")
BACKGROUNDS = ("zero", "constant", "wide", "empirical")
REFERENCE_CELL = "confusion_deploy|joint|empirical"


@dataclass
class AblationSpec:
    evidence: Sequence[str] = EVIDENCE
    structures: Sequence[str] = STRUCTURES
    backgrounds: Sequence[str] = BACKGROUNDS
    detour_pct: float = 25.0
    alphas: Sequence[float] = (0.0, 0.5, 0.75, 0.9)
    kappas: Sequence[float] = (0.0, 1.0, 2.0)
    k_shortest: int = 3
    prior_normal_share: float = 0.95
    buffer_m: float = 50.0
    unknown_share: float = 0.5
    include_baselines: bool = True


# ---------------------------------------------------------------------------
# Ground truth on edges
# ---------------------------------------------------------------------------


def _seg_dist(px, py, ax, ay, bx, by) -> np.ndarray:
    """Point-to-segment distance, vectorised over segments."""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(L2 > 0, ((px - ax) * dx + (py - ay) * dy) / np.where(L2 > 0, L2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def edge_incident_counts(network: RoadNetwork, incidents, buffer_m: float = 50.0,
                         weighted: bool = False) -> np.ndarray:
    """Each incident is assigned to its NEAREST edge within `buffer_m`."""
    from scipy.spatial import cKDTree

    E = len(network.edges)
    out = np.zeros(E)
    if not incidents or not E:
        return out
    a = np.array([[network.nodes[e.u].x, network.nodes[e.u].y] for e in network.edges])
    b = np.array([[network.nodes[e.v].x, network.nodes[e.v].y] for e in network.edges])
    mid = (a + b) / 2.0
    half = np.hypot(*(b - a).T) / 2.0
    tree = cKDTree(mid)
    reach = float(half.max()) + buffer_m
    for inc in incidents:
        x, y = project_latlng(network, inc.lat, inc.lng)
        cand = np.array(tree.query_ball_point([x, y], reach), dtype=np.int64)
        if not len(cand):
            continue
        d = _seg_dist(x, y, a[cand, 0], a[cand, 1], b[cand, 0], b[cand, 1])
        k = int(np.argmin(d))
        if d[k] <= buffer_m:
            w = severity_of(inc.mapped_class) * max(1, inc.count) if weighted else max(1, inc.count)
            out[cand[k]] += w
    return out


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import rankdata

    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _platt(score: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    from scipy.optimize import minimize

    z = np.log(np.clip(score, 1e-6, 1 - 1e-6) / (1 - np.clip(score, 1e-6, 1 - 1e-6)))

    def nll(w):
        s = w[0] + w[1] * z
        return float(np.sum(np.logaddexp(0.0, s) - y * s) + 1e-3 * (w @ w))

    r = minimize(nll, np.array([0.0, 1.0]), method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def map_metrics(edge_risk: np.ndarray, lengths: np.ndarray, y_fit: np.ndarray,
                y_test_count: np.ndarray, top_share: float = 0.10) -> Dict[str, float]:
    y_test = (y_test_count > 0).astype(float)
    y_fit_b = (y_fit > 0).astype(float)
    out = {"auc": _auc(edge_risk, y_test)}
    order = np.argsort(-edge_risk, kind="stable")
    cum = np.cumsum(lengths[order])
    k = int(np.searchsorted(cum, top_share * lengths.sum(), side="right")) + 1
    flagged = order[:k]
    tot = y_test_count.sum()
    share_len = lengths[flagged].sum() / lengths.sum()
    out["pai@10"] = float((y_test_count[flagged].sum() / tot) / share_len) if tot else float("nan")
    if 0 < y_fit_b.sum() < len(y_fit_b):
        a, b = _platt(edge_risk, y_fit_b)
        z = np.log(np.clip(edge_risk, 1e-6, 1 - 1e-6) / (1 - np.clip(edge_risk, 1e-6, 1 - 1e-6)))
        p = 1.0 / (1.0 + np.exp(-(a + b * z)))
        out["brier_platt"] = float(np.mean((p - y_test) ** 2))
        out["ece_platt"] = float(binary_ece(p, y_test, 10))
    out["base_rate_test"] = float(y_test.mean())
    return out


# ---------------------------------------------------------------------------
# Evidence pipelines
# ---------------------------------------------------------------------------


def evidence_inputs(name: str, detections, calib: CalibrationArtifact,
                    bank_temperature: float, prior_normal_share: float):
    """(detections, sensor) for one evidence pipeline."""
    T_cal = float(calib.temperature)
    if name == "raw":
        dets = retemper_detections(detections, bank_temperature, 1.0)
        sensor = SensorModel.from_artifact(CalibrationArtifact.identity(calib.class_names),
                                           prior_normal_share)
    elif name == "temperature":
        dets = retemper_detections(detections, bank_temperature, T_cal)
        sensor = SensorModel.from_artifact(CalibrationArtifact.identity(calib.class_names),
                                           prior_normal_share)
    elif name == "confusion_train":
        dets = retemper_detections(detections, bank_temperature, T_cal)
        sensor = SensorModel.from_artifact(calib, None)
    elif name == "confusion_deploy":
        dets = retemper_detections(detections, bank_temperature, T_cal)
        sensor = SensorModel.from_artifact(calib, prior_normal_share)
    else:
        raise ValueError(f"unknown evidence pipeline {name!r}")
    return dets, sensor


# ---------------------------------------------------------------------------
# One benchmark instance
# ---------------------------------------------------------------------------


def _pred_pm(summary: Dict[str, float], length_m: float) -> float:
    return summary["mean"] / max(length_m, 1e-9)


def _route_row(net, route, sp, summ_route, summ_sp, test_inc, buffer_m, unknown_share,
               realised_sp_pm):
    real_pm = realised_exposure(net, route, test_inc, buffer_m)
    real_tot = realised_exposure(net, route, test_inc, buffer_m, per_km=False)
    same = tuple(route.nodes) == tuple(sp.nodes)
    claimed = (not same) and summ_route is not None and summ_sp is not None and \
        summ_route["mean"] < summ_sp["mean"] - 1e-9
    unobs = summ_route["unobserved_fraction"] if summ_route else None
    return {
        "realised_per_km": real_pm, "realised_total": real_tot,
        "detour_pct": (route.length_m / sp.length_m - 1.0) * 100.0 if sp.length_m else 0.0,
        "same_as_shortest": same,
        "pred_mean": summ_route["mean"] if summ_route else None,
        "pred_q10": summ_route["q10"] if summ_route else None,
        "pred_q90": summ_route["q90"] if summ_route else None,
        "pred_std": summ_route["std"] if summ_route else None,
        "unobserved_fraction": unobs,
        "unknown": bool(unobs is not None and unobs >= unknown_share),
        "claimed_reduction": bool(claimed),
        "false_claim": bool(claimed and real_pm > realised_sp_pm + 1e-12),
    }


def run_instance(
    network: RoadNetwork,
    bm: Benchmark,
    calib: CalibrationArtifact,
    bank_temperature: float,
    pairs: Sequence[Tuple[str, str]],
    spec: Optional[AblationSpec] = None,
    rcfg: Optional[RiskConfig] = None,
    ucfg: Optional[UncertaintyConfig] = None,
    now: Optional[float] = None,
) -> Dict[str, object]:
    """All cells + baselines on one benchmark (cameras must be attached)."""
    spec = spec or AblationSpec()
    rcfg = rcfg or RiskConfig()
    ucfg = ucfg or UncertaintyConfig(distance="network")
    now = now if now is not None else bm.meta["t_split"]
    lengths = np.array([e.length_m for e in network.edges])
    y_fit = edge_incident_counts(network, bm.fit_incidents, spec.buffer_m)
    y_test = edge_incident_counts(network, bm.test_incidents, spec.buffer_m)
    kc = KernelCache(network, rcfg, ucfg.distance)

    # Shortest paths once.
    sps = {}
    for s, t in pairs:
        sp = shortest_path(network, s, t)
        if sp is not None and sp.length_m > 0:
            sps[(s, t)] = (sp, realised_exposure(network, sp, bm.test_incidents, spec.buffer_m))

    cells: Dict[str, Dict] = {}
    for ev in spec.evidence:
        dets, sensor = evidence_inputs(ev, bm.detections, calib, bank_temperature,
                                       spec.prior_normal_share)
        base = build_network_risk_field(network, dets, sensor, rcfg, ucfg, now=now,
                                        kernel_cache=kc)
        for bg in spec.backgrounds:
            fb = rebackground(base, bg)
            mm = map_metrics(fb._mean.copy(), lengths, y_fit, y_test)
            scorers = {st: (fb if st == "joint" else decorrelate(fb, ucfg.seed + 1))
                       for st in spec.structures}
            rows = {st: [] for st in spec.structures}
            for (s, t), (sp, sp_real) in sps.items():
                cands = risk_averse_candidates(network, fb, s, t, alphas=spec.alphas,
                                               kappas=spec.kappas,
                                               k_shortest=spec.k_shortest)
                for st, sf in scorers.items():
                    scored = [ScoredRoute(c.route, sf.route_risk_summary(c.route), c.origins)
                              for c in cands]
                    pick = lowest_cvar_within_detour(scored, sp.length_m, spec.detour_pct)
                    route = pick.route if pick else sp
                    summ_r = pick.risk if pick else sf.route_risk_summary(sp)
                    summ_sp = sf.route_risk_summary(sp)
                    row = _route_row(network, route, sp, summ_r, summ_sp, bm.test_incidents,
                                     spec.buffer_m, spec.unknown_share, sp_real)
                    row["pair"] = [s, t]
                    rows[st].append(row)
            for st in spec.structures:
                cells[f"{ev}|{st}|{bg}"] = {"map": mm, "rows": rows[st]}

    baselines: Dict[str, Dict] = {}
    if spec.include_baselines:
        cp = CameraPresenceField(network, rcfg, ucfg.distance, kernel_cache=kc,
                                 camera_ids=[c.id for c in bm.cameras])
        legacy = build_risk_field(network, bm.detections, cfg=rcfg, now=now)
        legacy_risk = np.array(legacy.all_edge_risks())
        bl_rows = {"shortest": [], "camera_presence": [], "legacy": []}
        for (s, t), (sp, sp_real) in sps.items():
            bl_rows["shortest"].append(_route_row(network, sp, sp, None, None,
                                                  bm.test_incidents, spec.buffer_m,
                                                  spec.unknown_share, sp_real) | {"pair": [s, t]})
            for name, fld in (("camera_presence", cp), ("legacy", legacy)):
                pick = safest_within_detour(alpha_sweep(network, fld, s, t), sp,
                                            spec.detour_pct)
                bl_rows[name].append(_route_row(network, pick or sp, sp, None, None,
                                                bm.test_incidents, spec.buffer_m,
                                                spec.unknown_share, sp_real) | {"pair": [s, t]})
        baselines = {
            "shortest": {"map": None, "rows": bl_rows["shortest"]},
            "camera_presence": {"map": map_metrics(np.array(cp.all_edge_risks()), lengths,
                                                   y_fit, y_test),
                                "rows": bl_rows["camera_presence"]},
            "legacy": {"map": map_metrics(legacy_risk, lengths, y_fit, y_test),
                       "rows": bl_rows["legacy"]},
        }
    return {"cells": cells, "baselines": baselines, "n_pairs": len(sps),
            "meta": bm.meta}


# ---------------------------------------------------------------------------
# Summaries and tests across instances (seeds)
# ---------------------------------------------------------------------------


def _summ_rows(rows: List[Dict]) -> Dict[str, float]:
    if not rows:
        return {}
    r = np.array([x["realised_per_km"] for x in rows])
    k = max(1, int(math.ceil(0.1 * len(r))))
    out = {"n": len(rows), "realised_per_km_mean": float(r.mean()),
           "realised_per_km_worst_decile": float(np.sort(r)[-k:].mean()),
           "detour_pct_mean": float(np.mean([x["detour_pct"] for x in rows])),
           "same_as_shortest_rate": float(np.mean([x["same_as_shortest"] for x in rows]))}
    if rows[0]["pred_mean"] is not None:
        half = len(rows) // 2
        scale = fit_exposure_scale([x["pred_mean"] for x in rows[:half]],
                                   [x["realised_total"] for x in rows[:half]])
        cov = interval_coverage([x["pred_q10"] for x in rows[half:]],
                                [x["pred_q90"] for x in rows[half:]],
                                [x["realised_total"] for x in rows[half:]], scale)
        out.update({"interval_coverage_80": cov["coverage"],
                    "interval_width": cov["mean_width"],
                    "unknown_rate": float(np.mean([x["unknown"] for x in rows])),
                    "claimed_reduction_rate": float(np.mean([x["claimed_reduction"] for x in rows])),
                    "false_claim_rate": float(np.mean([x["false_claim"] for x in rows]))})
        fc = [x for x in rows if x["false_claim"]]
        out["false_claims_mostly_unobserved_share"] = (
            float(np.mean([x["unknown"] for x in fc])) if fc else float("nan"))
    return out


def summarise(instances: List[Dict]) -> Dict[str, object]:
    """Pool OD pairs across instances; test every cell/baseline against the
    reference cell on realised exposure per km (paired by OD pair)."""
    names = list(instances[0]["cells"]) + list(instances[0]["baselines"])

    def rows_of(name: str) -> List[Dict]:
        out = []
        for inst in instances:
            src = inst["cells"].get(name) or inst["baselines"].get(name)
            out.extend(src["rows"])
        return out

    def maps_of(name: str) -> List[Dict]:
        out = []
        for inst in instances:
            src = inst["cells"].get(name) or inst["baselines"].get(name)
            if src["map"]:
                out.append(src["map"])
        return out

    table: Dict[str, Dict] = {}
    for n in names:
        row = _summ_rows(rows_of(n))
        maps = maps_of(n)
        if maps:
            for k in maps[0]:
                vals = [m[k] for m in maps if m.get(k) is not None and not
                        (isinstance(m[k], float) and math.isnan(m[k]))]
                row[f"map_{k}"] = float(np.mean(vals)) if vals else float("nan")
        row["per_seed_realised_per_km"] = [
            float(np.mean([x["realised_per_km"] for x in
                           (inst["cells"].get(n) or inst["baselines"].get(n))["rows"]]))
            for inst in instances]
        table[n] = row

    tests: Dict[str, Dict] = {}
    pvals: Dict[str, float] = {}
    ref = [x["realised_per_km"] for x in rows_of(REFERENCE_CELL)] \
        if REFERENCE_CELL in names else None
    if ref is not None:
        for n in names:
            if n == REFERENCE_CELL:
                continue
            other = [x["realised_per_km"] for x in rows_of(n)]
            # d = reference - other; negative = reference walks past fewer incidents.
            t = paired_test(other, ref)
            tests[f"{REFERENCE_CELL} vs {n}"] = t
            pvals[f"{REFERENCE_CELL} vs {n}"] = t.get("p_value", 1.0)
    return {"table": table, "tests_vs_reference": tests,
            "holm_adjusted": holm(pvals) if pvals else {},
            "reference_cell": REFERENCE_CELL,
            "n_instances": len(instances)}


def factor_effects(table: Dict[str, Dict], metric: str = "realised_per_km_mean") -> Dict[str, Dict]:
    """Main effect of each factor: mean of `metric` over the cells at each level."""
    cells = {k: v for k, v in table.items() if k.count("|") == 2}
    out: Dict[str, Dict] = {}
    for pos, fac in enumerate(("evidence", "structure", "background")):
        levels: Dict[str, List[float]] = {}
        for k, v in cells.items():
            if metric in v and v[metric] is not None:
                levels.setdefault(k.split("|")[pos], []).append(v[metric])
        out[fac] = {lv: float(np.mean(xs)) for lv, xs in levels.items()}
    return out


# ---------------------------------------------------------------------------
# Classifier-quality break-even sweep
# ---------------------------------------------------------------------------


def mix_bank_with_oracle(bank, lam: float):
    """A synthetically IMPROVED classifier: p' = lam * onehot(true) + (1-lam) p.

    lam = 0 is the real classifier, lam = 1 a perfect one. A stress-test knob
    for "how good must the detector be before video evidence helps the
    decision?", not a model of any real classifier. Keeps clip ids.
    """
    from ..geo.benchmark import ClipBank

    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    ent = {}
    for cls, rows in bank.entries.items():
        new_rows = []
        for cid, probs in rows:
            q = {k: (1.0 - lam) * float(v) + (lam if k == cls else 0.0)
                 for k, v in probs.items()}
            z = sum(q.values())
            new_rows.append((cid, {k: v / z for k, v in q.items()}))
        ent[cls] = new_rows
    return ClipBank(entries=ent, source_split=f"{bank.source_split}+oracle_mix={lam}")


def retemper_bank(bank, from_T: float, to_T: float):
    """Clip bank with every probability vector moved from from_T to to_T."""
    from ..geo.benchmark import ClipBank
    from ..risk.field_variants import retemper_probs

    ent = {c: [(cid, retemper_probs(p, from_T, to_T)) for cid, p in rows]
           for c, rows in bank.entries.items()}
    return ClipBank(entries=ent, source_split=bank.source_split)


def mix_calibration_with_oracle(calib: CalibrationArtifact, lam: float) -> CalibrationArtifact:
    """Calibration consistent with mix_bank_with_oracle applied to an ALREADY
    calibrated bank: temperature 1, confusion counts moved toward the
    diagonal by lam (each true-class row keeps its total)."""
    import dataclasses

    C = np.asarray(calib.confusion_counts, dtype=np.float64)
    mixed = (1.0 - lam) * C + lam * np.diag(C.sum(axis=1))
    return dataclasses.replace(calib, temperature=1.0, confusion_counts=mixed.tolist(),
                               split=f"{calib.split}+oracle_mix={lam}")
