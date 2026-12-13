#!/usr/bin/env python
"""
Run the novelty experiments C1-C6 (see NOVELTY.md).

SMOKE MODE -- pipeline check only, numbers mean NOTHING:
    python experiments/novelty/run_novelty_experiments.py --smoke
    python experiments/novelty/run_novelty_experiments.py --smoke --only c2 --quick

REAL MODE (for the paper; see NOVELTY.md "Run order"):
    python experiments/novelty/run_novelty_experiments.py \\
        --network outputs/chicago_network.json \\
        --incidents data/raw/chicago_incidents.csv \\
        --lat-col Latitude --lng-col Longitude --date-col Date --category-col "Primary Type" \\
        --clip-bank outputs/evaluation/clip_bank_test.json \\
        --calibration outputs/evaluation/calibration.json \\
        --val-logits outputs/evaluation/val_logits.npz \\
        --t-start 2025-01-01 --t-split 2025-04-01 --t-end 2025-05-01

The clip bank written by `detection.evaluate --clip-bank --calibration ...`
already has the calibration temperature applied; --bank-temperature defaults
to that temperature. Set it to 1.0 if the bank was built WITHOUT --calibration.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pedsafe.config import RiskConfig, UncertaintyConfig  # noqa: E402
from pedsafe.detection.calibration import CalibrationArtifact, softmax  # noqa: E402
from pedsafe.evaluation import conformal, decision_ablation as C1, equity_audit as C3  # noqa: E402
from pedsafe.evaluation import hawkes_eval, voi  # noqa: E402
from pedsafe.evaluation.routing_eval import sample_pairs  # noqa: E402
from pedsafe.evaluation.smoke import SMOKE_BANNER, smoke_classifier, smoke_incidents  # noqa: E402
from pedsafe.evaluation.uncertainty_eval import realised_exposure  # noqa: E402
from pedsafe.geo.benchmark import (  # noqa: E402
    SIMULATED_COUPLING_BANNER, ClipBank, attach_cameras, build_benchmark,
)
from pedsafe.geo.crime_data import load_incidents_csv  # noqa: E402
from pedsafe.geo.release import export_release  # noqa: E402
from pedsafe.network.graph import Camera, RoadNetwork, build_virtual_network  # noqa: E402
from pedsafe.risk.field_variants import CameraPresenceField, rebackground  # noqa: E402
from pedsafe.risk.network_field import KernelCache, build_network_risk_field  # noqa: E402
from pedsafe.risk.soft_hawkes import (  # noqa: E402
    DetectorSim, MarkModel, camera_distance_matrix,
)
from pedsafe.routing.dijkstra import alpha_sweep, safest_within_detour, shortest_path  # noqa: E402


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: float(o)
                               if isinstance(o, (np.floating, np.integer)) else str(o)))


class Ctx:
    """Everything the experiments share."""


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


def setup(args) -> Ctx:
    c = Ctx()
    c.args = args
    c.rcfg = RiskConfig()
    c.ucfg = UncertaintyConfig(distance="network", n_scenarios=args.scenarios, seed=0)
    if args.smoke:
        c.net = build_virtual_network()
        c.t0 = 1_750_000_000.0
        c.t1 = c.t0 + 45 * 86400
        c.t2 = c.t0 + 60 * 86400
        c.incidents = smoke_incidents(c.net, c.t0, c.t2, 7, n=600, hotspot_share=0.8)
        sc = smoke_classifier()
        c.calib = sc.calibration()
        c.bank = sc.clip_bank_raw()
        c.bank_T = 1.0
        c.val_probs = sc.val_probs(c.calib.temperature)
        c.val_labels = sc.val_labels
    else:
        need = [args.network, args.incidents, args.clip_bank, args.calibration,
                args.t_start, args.t_split, args.t_end]
        if not all(need):
            raise SystemExit("real mode needs --network --incidents --clip-bank "
                             "--calibration --t-start --t-split --t-end (or --smoke)")
        c.net = RoadNetwork.load(args.network)
        c.incidents = load_incidents_csv(args.incidents, lat_col=args.lat_col,
                                         lng_col=args.lng_col, date_col=args.date_col,
                                         category_col=args.category_col)
        c.bank = ClipBank.load(args.clip_bank)
        c.calib = CalibrationArtifact.load(args.calibration)
        c.bank_T = (args.bank_temperature if args.bank_temperature is not None
                    else float(c.calib.temperature))
        c.t0, c.t1, c.t2 = _ts(args.t_start), _ts(args.t_split), _ts(args.t_end)
        c.val_probs = c.val_labels = None
        if args.val_logits:
            z = np.load(args.val_logits, allow_pickle=False)
            c.val_probs = softmax(z["logits"], c.calib.temperature)
            c.val_labels = z["labels"]
    # Bank at the calibration temperature (what a deployed system would see).
    c.bank_cal = C1.retemper_bank(c.bank, c.bank_T, float(c.calib.temperature))
    return c


def _benchmark(c: Ctx, seed: int, **kw):
    a = c.args
    bm = build_benchmark(c.net, c.incidents, c.bank, c.t0, c.t1, c.t2,
                         camera_fraction=a.camera_fraction, radius_m=a.radius_m,
                         window_hours=a.window_hours, seed=seed, **kw)
    attach_cameras(c.net, bm.cameras)
    return bm


def _detach(c: Ctx, bm) -> None:
    for cam in bm.cameras:
        c.net.cameras.pop(cam.id, None)


# ---------------------------------------------------------------------------
# C1 decision-level ablation
# ---------------------------------------------------------------------------


def run_c1(c: Ctx, out: Path) -> dict:
    a = c.args
    spec = C1.AblationSpec(detour_pct=a.detour_pct, prior_normal_share=a.prior_normal_share)
    ref_spec = C1.AblationSpec(evidence=("confusion_deploy",), structures=("joint",),
                               backgrounds=("empirical",), detour_pct=a.detour_pct,
                               prior_normal_share=a.prior_normal_share)
    insts, shuffled = [], []
    for seed in a.seeds:
        pairs = sample_pairs(c.net, a.pairs, seed=seed)
        bm = _benchmark(c, seed)
        insts.append(C1.run_instance(c.net, bm, c.calib, c.bank_T, pairs, spec, c.rcfg, c.ucfg))
        _detach(c, bm)
        bm = _benchmark(c, seed, shuffle_evidence=True)
        shuffled.append(C1.run_instance(c.net, bm, c.calib, c.bank_T, pairs, ref_spec,
                                        c.rcfg, c.ucfg))
        _detach(c, bm)
        print(f"  C1 seed {seed}: {insts[-1]['n_pairs']} pairs")
    S = C1.summarise(insts)
    S["factor_effects_realised"] = C1.factor_effects(S["table"])
    S["factor_effects_map_auc"] = C1.factor_effects(S["table"], "map_auc")
    S["shuffled_evidence_control"] = C1.summarise(shuffled)["table"]

    # Classifier-quality break-even sweep (reference pipeline + baselines).
    sweep = {}
    for lam in a.oracle_mix:
        bank = C1.mix_bank_with_oracle(c.bank_cal, lam)
        cal = C1.mix_calibration_with_oracle(c.calib, lam)
        ins = []
        for seed in a.seeds:
            pairs = sample_pairs(c.net, a.pairs, seed=seed)
            bm = build_benchmark(c.net, c.incidents, bank, c.t0, c.t1, c.t2,
                                 camera_fraction=a.camera_fraction, radius_m=a.radius_m,
                                 window_hours=a.window_hours, seed=seed)
            attach_cameras(c.net, bm.cameras)
            ins.append(C1.run_instance(c.net, bm, cal, 1.0, pairs, ref_spec, c.rcfg, c.ucfg))
            _detach(c, bm)
        t = C1.summarise(ins)["table"]
        sweep[str(lam)] = {k: {m: t[k].get(m) for m in ("realised_per_km_mean", "map_auc",
                                                         "map_pai@10", "detour_pct_mean")}
                           for k in (C1.REFERENCE_CELL, "camera_presence", "shortest", "legacy")}
    S["classifier_quality_sweep"] = sweep

    # Deployment-prior misspecification sweep.
    prior = {}
    for share in a.prior_shares:
        sp_ = C1.AblationSpec(evidence=("confusion_deploy",), structures=("joint",),
                              backgrounds=("empirical",), detour_pct=a.detour_pct,
                              prior_normal_share=share, include_baselines=False)
        ins = []
        for seed in a.seeds:
            pairs = sample_pairs(c.net, a.pairs, seed=seed)
            bm = _benchmark(c, seed)
            ins.append(C1.run_instance(c.net, bm, c.calib, c.bank_T, pairs, sp_, c.rcfg, c.ucfg))
            _detach(c, bm)
        t = C1.summarise(ins)["table"][C1.REFERENCE_CELL]
        prior[str(share)] = {m: t.get(m) for m in ("realised_per_km_mean", "map_auc",
                                                    "map_brier_platt", "false_claim_rate")}
    S["prior_misspecification_sweep"] = prior

    _dump(out / "c1_ablation.json", S)
    with (out / "c1_table.csv").open("w", newline="") as fh:
        cols = ["cell", "realised_per_km_mean", "realised_per_km_worst_decile",
                "detour_pct_mean", "map_auc", "map_pai@10", "map_brier_platt",
                "interval_coverage_80", "unknown_rate", "false_claim_rate",
                "false_claims_mostly_unobserved_share"]
        w = csv.writer(fh)
        w.writerow(cols + ["p_vs_reference_holm"])
        for k, v in S["table"].items():
            key = f"{C1.REFERENCE_CELL} vs {k}"
            w.writerow([k] + [v.get(col) for col in cols[1:]] + [S["holm_adjusted"].get(key)])
    _fig_c1(S, out)
    return S


# ---------------------------------------------------------------------------
# C2 soft-event Hawkes
# ---------------------------------------------------------------------------


def run_c2(c: Ctx, out: Path) -> dict:
    a = c.args
    det = DetectorSim.from_clip_bank(c.bank_cal, a.threshold)
    if c.val_probs is not None:
        mark = MarkModel.from_probs(c.val_probs, c.val_labels, c.calib.class_names, a.threshold)
    else:
        warnings.warn("No --val-logits: MarkModel.from_calibration has NO fired-clip Platt "
                      "calibration. On the smoke classifier that made mixture_prior "
                      "collapse. Re-run detection.evaluate --calibrate to get val_logits.npz.")
        mark = MarkModel.from_calibration(c.calib)
    bm = _benchmark(c, a.seeds[0])
    ids = [cam.id for cam in bm.cameras]
    D = camera_distance_matrix(c.net, ids, a.hawkes_cutoff_m)
    res = {"detector": {"recall": det.recall, "far": det.far, "n_crime_fired": len(det.crime_fired_p),
                        "n_normal_fired": len(det.normal_fired_p)},
           "mark_model": mark.to_dict(), "n_cameras": len(ids)}
    T_fit = 120.0 if a.quick else 180.0
    res["study_A_simulation"] = hawkes_eval.simulation_study(
        D, det, mark, a.seeds, a.clips_per_day, T_fit=T_fit, T_test=30.0)
    if not a.quick:
        res["shrinkage_sensitivity"] = {
            str(s): hawkes_eval.simulation_study(D, det, mark, a.seeds, a.clips_per_day[:1],
                                                 T_fit=T_fit, T_test=30.0,
                                                 fit_kwargs={"shrink_days": s})["aggregate"]
            for s in (1.0, 7.0)}
    res["study_B_real_incidents"] = hawkes_eval.real_incident_study(
        c.net, ids, D, c.incidents, c.t0, c.t1, c.t2, det, mark, a.seeds, a.clips_per_day,
        radius_m=a.radius_m)
    _detach(c, bm)
    _dump(out / "c2_hawkes.json", res)
    _fig_c2(res, out)
    return res


# ---------------------------------------------------------------------------
# C3 coverage-bias / equity audit
# ---------------------------------------------------------------------------


def _load_audit_cameras(c: Ctx, path: str):
    from pedsafe.geo.benchmark import project_latlng

    cams = []
    with open(path, newline="", encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            lat, lng = float(row["lat"]), float(row["lng"])
            x, y = project_latlng(c.net, lat, lng)
            nid = c.net.nearest_node(x, y)
            cams.append(Camera(id=f"au_{i:04d}", x=x, y=y, name=row.get("name", f"audit {i}"),
                               node_id=nid, lat=lat, lng=lng))
    return cams


def run_c3(c: Ctx, out: Path) -> dict:
    a = c.args
    if a.node_areas:
        node_area = {}
        with open(a.node_areas, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                node_area[row["node_id"]] = row["area_id"]
        edge_area = C3.edge_areas_from_nodes(c.net, node_area)
    else:
        edge_area = C3.edge_areas_grid(c.net, a.grid_cell_m)
    areas = sorted(set(edge_area))
    if a.area_indicators:
        indicators = C3.load_area_csv(a.area_indicators, a.area_key)
    elif c.args.smoke:
        rng = np.random.default_rng(3)
        indicators = {ar: {"SMOKE_random_indicator": float(rng.normal())} for ar in areas}
    else:
        indicators = None
    n_cam = max(3, int(round(a.camera_fraction * len(c.net.nodes))))
    deployed = (_load_audit_cameras(c, a.audit_cameras) if a.audit_cameras
                else C3.place_cameras_clustered(c.net, n_cam, seed=1))
    layouts = {"as_deployed" if a.audit_cameras else "clustered(SMOKE layout)": deployed,
               "uniform_counterfactual": C3.place_cameras_uniform(c.net, len(deployed), seed=1)}
    res = {"n_areas": len(areas), "indicator_source": a.area_indicators or
           ("SMOKE random" if c.args.smoke else None), "layouts": {}}
    for lname, cams in layouts.items():
        per_seed = {}
        for seed in a.seeds:
            bm = _benchmark(c, seed, cameras=cams)
            dets, sensor = C1.evidence_inputs("confusion_deploy", bm.detections, c.calib,
                                              c.bank_T, c.args.prior_normal_share)
            kc = KernelCache(c.net, c.rcfg, c.ucfg.distance)
            base = build_network_risk_field(c.net, dets, sensor, c.rcfg, c.ucfg,
                                            now=c.t1, kernel_cache=kc)
            fields = {"evidence_only": rebackground(base, "zero"),
                      "camera_presence": CameraPresenceField(c.net, c.rcfg, c.ucfg.distance,
                                                             kc, [x.id for x in cams]),
                      "unobserved_not_safe": rebackground(base, "empirical")}
            dens = C3.camera_density(c.net, edge_area, [x.id for x in cams])
            pairs = sample_pairs(c.net, a.pairs, seed=seed)
            for cname, fld in fields.items():
                pr, real = [], []
                for s, t in pairs:
                    sp = shortest_path(c.net, s, t)
                    if sp is None:
                        continue
                    ch = safest_within_detour(alpha_sweep(c.net, fld, s, t), sp, a.detour_pct) or sp
                    pr.append((sp, ch))
                    real.append(realised_exposure(c.net, ch, bm.test_incidents))
                burden = C3.avoidance_burden(c.net, pr, edge_area)
                per_seed.setdefault(cname, []).append(
                    C3.summarise_condition(burden, dens, indicators, real, seed=seed))
            _detach(c, bm)
        res["layouts"][lname] = {cn: _mean_dicts(v) for cn, v in per_seed.items()}
    _dump(out / "c3_equity.json", res)
    return res


def _mean_dicts(ds):
    """Average numeric leaves of a list of same-shaped dicts."""
    if isinstance(ds[0], dict):
        return {k: _mean_dicts([d[k] for d in ds if k in d]) for k in ds[0]}
    vals = [v for v in ds if isinstance(v, (int, float)) and not
            (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------------------
# C4 value of information
# ---------------------------------------------------------------------------


def run_c4(c: Ctx, out: Path) -> dict:
    a = c.args
    sel, outage = [], []
    for seed in a.seeds:
        bm = _benchmark(c, seed)
        dets, sensor = C1.evidence_inputs("confusion_deploy", bm.detections, c.calib,
                                          c.bank_T, c.args.prior_normal_share)
        bm.detections = dets
        pairs = sample_pairs(c.net, max(10, a.pairs // 2), seed=seed)
        ids = [x.id for x in bm.cameras]
        init = random.Random(seed).sample(ids, max(2, len(ids) // 3))
        budget = min(a.voi_budget, len(ids) - len(init))
        sel.append(voi.run_selection(c.net, bm, sensor, pairs, init, budget, c.rcfg, c.ucfg,
                                     detour_pct=a.detour_pct, seed=seed))
        outage.append(voi.run_outage(c.net, bm, sensor, pairs, c.rcfg, c.ucfg,
                                     detour_pct=a.detour_pct, seed=seed,
                                     n_draws=3 if a.quick else 5))
        _detach(c, bm)
        print(f"  C4 seed {seed}: {len(ids)} cameras, {len(init)} initially monitored")
    policies = [k for k in sel[0]["curves"] if not k.startswith("random#")]
    mean_curves = {}
    for p in policies:
        steps = min(len(s["curves"][p]["curve"]) for s in sel)
        mean_curves[p] = [{m: float(np.mean([s["curves"][p]["curve"][i][m] for s in sel]))
                           for m in ("n_added", "route_sd_per_km", "unknown_rate",
                                     "realised_per_km", "regret_vs_full")} for i in range(steps)]
    out_curve = []
    for i, row in enumerate(outage[0]["curve"]):
        out_curve.append({k: float(np.mean([o["curve"][i][k] for o in outage
                                            if i < len(o["curve"])])) for k in row})
    res = {"selection_mean_curves": mean_curves, "outage_mean_curve": out_curve,
           "per_seed_selection": sel, "per_seed_outage": outage}
    _dump(out / "c4_voi.json", res)
    _fig_c4(res, out)
    return res


# ---------------------------------------------------------------------------
# C5 release, C6 conformal
# ---------------------------------------------------------------------------


def run_c5(c: Ctx, out: Path) -> dict:
    bm = _benchmark(c, c.args.seeds[0])
    files = export_release(bm, out / "benchmark_release",
                           network=c.net if c.args.release_network else None,
                           extra_meta={"smoke": c.args.smoke})
    _detach(c, bm)
    return {"files": files}


def run_c6(c: Ctx, out: Path) -> dict:
    a = c.args
    W = a.conformal_windows
    runs = []
    for seed in a.seeds:
        bm = _benchmark(c, seed)
        dets, sensor = C1.evidence_inputs("confusion_deploy", bm.detections, c.calib,
                                          c.bank_T, c.args.prior_normal_share)
        fld = rebackground(build_network_risk_field(c.net, dets, sensor, c.rcfg, c.ucfg,
                                                    now=c.t1), "empirical")
        dec = voi.decide(c.net, fld, sample_pairs(c.net, a.pairs, seed=seed), a.detour_pct)
        edges = np.linspace(c.t1, c.t2, W + 1)
        windows = []
        for w in range(W):
            inc_w = [i for i in bm.test_incidents if edges[w] <= i.timestamp < edges[w + 1]]
            windows.append({k: np.array([d["summary"][k] for d in dec])
                            for k in ("mean", "q10", "q90")} |
                           {"sd": np.array([d["summary"]["std"] for d in dec]),
                            "y": np.array([realised_exposure(c.net, d["chosen"], inc_w, per_km=False)
                                           for d in dec])})
        runs.append(conformal.rolling_route_conformal(windows, alpha=0.2, gamma=0.05))
        _detach(c, bm)
    summ = {k: float(np.mean([r["summary"][k] for r in runs])) for k in runs[0]["summary"]}
    res = {"summary_mean_over_seeds": summ, "runs": runs, "n_windows": W}
    _dump(out / "c6_conformal.json", res)
    return res


# ---------------------------------------------------------------------------
# Figures (matplotlib, headless)
# ---------------------------------------------------------------------------


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _stamp(fig, smoke: bool) -> None:
    if smoke:
        fig.text(0.5, 0.5, "SMOKE - NOT A RESULT", ha="center", va="center", fontsize=28,
                 color="red", alpha=0.25, rotation=25)


def _fig_c1(S, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, fac in zip(axes, ("evidence", "structure", "background")):
        d = S["factor_effects_realised"][fac]
        ax.bar(list(d), list(d.values()), color="#4472c4")
        ax.set_title(f"Main effect: {fac}")
        ax.set_ylabel("realised incidents / km")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    _stamp(fig, SMOKE[0])
    fig.savefig(out / "c1_factor_effects.png", dpi=150)
    plt.close(fig)
    sw = S["classifier_quality_sweep"]
    lams = sorted(sw, key=float)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    # Fixed colour per method: the AUC panel has no "shortest" line, and a
    # shifting colour cycle would draw another method in shortest's colour.
    styles = ((C1.REFERENCE_CELL, "proposed", "#1f77b4", "o"),
              ("camera_presence", "camera presence", "#ff7f0e", "s"),
              ("shortest", "shortest", "#2ca02c", "^"),
              ("legacy", "legacy", "#d62728", "D"))
    for k, lab, col, mk in styles:
        ax[0].plot([float(x) for x in lams], [sw[x][k]["realised_per_km_mean"] for x in lams],
                   marker=mk, color=col, label=lab)
        if k != "shortest":
            ax[1].plot([float(x) for x in lams], [sw[x][k]["map_auc"] for x in lams],
                       marker=mk, color=col, label=lab)
    ax[0].set_xlabel("oracle mix (0 = real classifier, 1 = perfect)")
    ax[0].set_ylabel("realised incidents / km")
    ax[1].set_xlabel("oracle mix")
    ax[1].set_ylabel("edge-map AUC")
    ax[1].axhline(0.5, color="grey", lw=0.8, ls="--")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    _stamp(fig, SMOKE[0])
    fig.savefig(out / "c1_classifier_break_even.png", dpi=150)
    plt.close(fig)


def _fig_c2(res, out):
    plt = _plt()
    agg = res["study_A_simulation"]["aggregate"]
    fits = ["hard", "weighted", "mixture_flat", "mixture_prior"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, p in zip(axes, ("mu_total_per_day", "kappa")):
        for i, (lvl, blk) in enumerate(agg.items()):
            vals = [blk["table"][f][p]["rmse_vs_oracle"] for f in fits]
            ax.bar(np.arange(len(fits)) + 0.38 * i, vals, width=0.38, label=lvl)
        ax.set_xticks(np.arange(len(fits)) + 0.19)
        ax.set_xticklabels(fits, rotation=20)
        ax.set_title(f"RMSE vs oracle-labels fit: {p}")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    _stamp(fig, SMOKE[0])
    fig.savefig(out / "c2_parameter_error.png", dpi=150)
    plt.close(fig)


def _fig_c4(res, out):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for p, curve in res["selection_mean_curves"].items():
        x = [r["n_added"] for r in curve]
        for ax, m in zip(axes[:2], ("route_sd_per_km", "unknown_rate")):
            ax.plot(x, [r[m] for r in curve], marker="o", label=p)
    axes[0].set_ylabel("route posterior SD per km")
    axes[1].set_ylabel("UNKNOWN-route rate")
    for ax in axes[:2]:
        ax.set_xlabel("cameras added")
    axes[0].legend(fontsize=7)
    oc = res["outage_mean_curve"]
    axes[2].plot([r["dropped_fraction"] for r in oc], [r["route_jaccard_vs_full"] for r in oc],
                 marker="o", label="route Jaccard vs full")
    axes[2].plot([r["dropped_fraction"] for r in oc], [r["unknown_rate"] for r in oc],
                 marker="s", label="UNKNOWN rate")
    axes[2].set_xlabel("share of cameras offline")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    _stamp(fig, SMOKE[0])
    fig.savefig(out / "c4_voi_and_outage.png", dpi=150)
    plt.close(fig)


SMOKE = [False]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def write_summary(results: dict, out: Path, smoke: bool) -> None:
    L = []
    if smoke:
        L += [f"# {SMOKE_BANNER}", ""]
    L += ["# Novelty experiments summary", "", f"> {SIMULATED_COUPLING_BANNER}", ""]
    if "c1" in results:
        t = results["c1"]["table"]
        L += ["## C1 decision-level ablation (selected rows)", "",
              "| cell | incidents/km | detour % | map AUC | PAI@10 | 80% interval coverage | false-claim rate |",
              "|---|---|---|---|---|---|---|"]
        for k in (C1.REFERENCE_CELL, "confusion_deploy|independent|empirical",
                  "confusion_deploy|joint|zero", "confusion_deploy|joint|wide",
                  "raw|joint|zero", "camera_presence", "legacy", "shortest"):
            v = t.get(k, {})

            def f(x):
                return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
            L.append(f"| {k} | {f(v.get('realised_per_km_mean'))} | {f(v.get('detour_pct_mean'))} | "
                     f"{f(v.get('map_auc'))} | {f(v.get('map_pai@10'))} | "
                     f"{f(v.get('interval_coverage_80'))} | {f(v.get('false_claim_rate'))} |")
        L.append("")
    if "c2" in results:
        L += ["## C2 soft-event Hawkes: RMSE vs oracle-labels fit", ""]
        for lvl, blk in results["c2"]["study_A_simulation"]["aggregate"].items():
            L.append(f"**{lvl}** (real share of fired detections "
                     f"{blk['mean_real_share_fired']:.2f}, {blk['n_seeds']} seeds)")
            L.append("")
            L.append("| fit | mu RMSE | kappa RMSE | sigma RMSE (m) | pred. loglik/event | event AUC |")
            L.append("|---|---|---|---|---|---|")
            for fn in ("hard", "weighted", "mixture_flat", "mixture_prior"):
                r = blk["table"][fn]
                L.append(f"| {fn} | {r['mu_total_per_day']['rmse_vs_oracle']:.3f} | "
                         f"{r['kappa']['rmse_vs_oracle']:.3f} | {r['sigma_m']['rmse_vs_oracle']:.1f} | "
                         f"{r['pred_loglik_per_event'] if r['pred_loglik_per_event'] is None else round(r['pred_loglik_per_event'], 3)} | "
                         f"{round(r['event_auc'], 3) if 'event_auc' in r else '-'} |")
            L.append(f"| classifier only | | | | | {blk['table']['classifier_only']['event_auc']:.3f} |")
            L.append("")
    if "c3" in results:
        L += ["## C3 equity audit", ""]
        for lay, conds in results["c3"]["layouts"].items():
            for cn, v in conds.items():
                bd = v["burden_vs_camera_density"]
                L.append(f"- {lay} / {cn}: Gini {v['gini_diverted']:.3f}, mean burden "
                         f"{v['mean_burden']:.3f}, rho(burden, camera density) {bd['rho']:.2f} "
                         f"[{bd['ci95_low']:.2f}, {bd['ci95_high']:.2f}], incidents/km "
                         f"{v.get('realised_per_km_mean', float('nan')):.3f}")
        L.append("")
    if "c4" in results:
        L += ["## C4 VoI: after the full budget (mean over seeds)", ""]
        for p, cur in results["c4"]["selection_mean_curves"].items():
            L.append(f"- {p}: route SD/km {cur[0]['route_sd_per_km']:.1f} -> {cur[-1]['route_sd_per_km']:.1f}; "
                     f"UNKNOWN {cur[0]['unknown_rate']:.2f} -> {cur[-1]['unknown_rate']:.2f}")
        L.append("")
    if "c6" in results:
        s = results["c6"]["summary_mean_over_seeds"]
        L += ["## C6 route-level intervals (nominal 0.80)", "",
              f"- Monte Carlo q10-q90: coverage {s['monte_carlo_coverage']:.3f}",
              f"- split conformal: coverage {s['split_conformal_coverage']:.3f}",
              f"- adaptive conformal: coverage {s['adaptive_conformal_coverage']:.3f}", ""]
    (out / "SUMMARY.md").write_text("\n".join(L))


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quick", action="store_true", help="fewer seeds/pairs (smoke checks)")
    ap.add_argument("--only", nargs="+", default=["c1", "c2", "c3", "c4", "c5", "c6"],
                    choices=["c1", "c2", "c3", "c4", "c5", "c6"])
    ap.add_argument("--network"), ap.add_argument("--incidents")
    ap.add_argument("--lat-col", default="latitude"), ap.add_argument("--lng-col", default="longitude")
    ap.add_argument("--date-col", default="date"), ap.add_argument("--category-col", default="category")
    ap.add_argument("--clip-bank"), ap.add_argument("--calibration")
    ap.add_argument("--val-logits", help="val_logits.npz from detection.evaluate --calibrate")
    ap.add_argument("--bank-temperature", type=float, default=None)
    ap.add_argument("--t-start"), ap.add_argument("--t-split"), ap.add_argument("--t-end")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--detour-pct", type=float, default=25.0)
    ap.add_argument("--scenarios", type=int, default=200)
    ap.add_argument("--camera-fraction", type=float, default=0.10)
    ap.add_argument("--radius-m", type=float, default=60.0)
    ap.add_argument("--window-hours", type=float, default=6.0)
    ap.add_argument("--threshold", type=float, default=0.5, help="detector firing threshold")
    ap.add_argument("--clips-per-day", type=float, nargs="+", default=[2.0, 6.0])
    ap.add_argument("--hawkes-cutoff-m", type=float, default=2000.0)
    ap.add_argument("--oracle-mix", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--prior-shares", type=float, nargs="+", default=[0.5, 0.8, 0.9, 0.95, 0.99])
    ap.add_argument("--prior-normal-share", type=float, default=0.95,
                    help="deployment share of Normal clips (an ASSUMPTION; see the sweep)")
    ap.add_argument("--voi-budget", type=int, default=6)
    ap.add_argument("--conformal-windows", type=int, default=5)
    ap.add_argument("--grid-cell-m", type=float, default=350.0)
    ap.add_argument("--node-areas", help="CSV node_id,area_id (e.g. census tracts)")
    ap.add_argument("--area-indicators", help="CSV with area key + numeric indicator columns")
    ap.add_argument("--area-key", default="area_id")
    ap.add_argument("--audit-cameras", help="CSV with lat,lng[,name] of the deployed layout")
    ap.add_argument("--release-network", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "outputs/evaluation/novelty"))
    args = ap.parse_args()
    if args.smoke and args.quick:
        args.seeds, args.pairs = args.seeds[:2], min(args.pairs, 16)
        args.oracle_mix, args.prior_shares = [0.0, 0.5, 1.0], [0.8, 0.95]
        args.voi_budget = min(args.voi_budget, 3)
        args.clips_per_day = args.clips_per_day[:1]
    elif args.smoke:
        args.seeds, args.pairs = args.seeds[:3], min(args.pairs, 30)
    SMOKE[0] = args.smoke
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        print(SMOKE_BANNER + "\n")
    c = setup(args)
    runners = {"c1": run_c1, "c2": run_c2, "c3": run_c3, "c4": run_c4, "c5": run_c5, "c6": run_c6}
    results, timing = {}, {}
    for k in args.only:
        t = time.time()
        print(f"[{k}] running ...")
        results[k] = runners[k](c, out)
        timing[k] = round(time.time() - t, 1)
        print(f"[{k}] done in {timing[k]} s")
    write_summary(results, out, args.smoke)
    _dump(out / "run_info.json", {"smoke": args.smoke, "args": vars(args), "timing_s": timing,
                                  "banner": SIMULATED_COUPLING_BANNER})
    print(f"\nOutputs -> {out}  (see SUMMARY.md)")
    if args.smoke:
        print(SMOKE_BANNER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
