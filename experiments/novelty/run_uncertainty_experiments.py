#!/usr/bin/env python
"""
Run the research-gap experiments (H1, H2-ablation, H3, N7) on the
semi-synthetic benchmark.

REAL MODE (use this for the paper)
    python experiments/novelty/run_uncertainty_experiments.py \
        --network  outputs/chicago_network.json \
        --incidents data/raw/chicago_incidents.csv \
        --lat-col Latitude --lng-col Longitude --date-col Date \
        --category-col "Primary Type" \
        --clip-bank outputs/evaluation/clip_bank_test.json \
        --calibration outputs/evaluation/calibration.json \
        --t-start 2025-01-01 --t-split 2025-04-01 --t-end 2025-05-01

SMOKE MODE (pipeline check only -- numbers mean NOTHING)
    python experiments/novelty/run_uncertainty_experiments.py --smoke

Smoke mode fabricates incidents and a clip bank on the virtual grid. It exists
so the code path can be tested without data; never report its numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pedsafe.config import RiskConfig, UncertaintyConfig  # noqa: E402
from pedsafe.detection.calibration import CalibrationArtifact, softmax  # noqa: E402
from pedsafe.evaluation.routing_eval import sample_pairs  # noqa: E402
from pedsafe.evaluation.uncertainty_eval import (  # noqa: E402
    camera_window_calibration, camera_window_labels, fit_exposure_scale,
    holm, interval_coverage, paired_test, raw_confidence_rate,
    realised_exposure, worst_decile_mean,
)
from pedsafe.geo.benchmark import (  # noqa: E402
    SIMULATED_COUPLING_BANNER, ClipBank, attach_cameras, build_benchmark,
    unproject_xy,
)
from pedsafe.geo.crime_data import CrimeIncident, load_incidents_csv  # noqa: E402
from pedsafe.network.graph import RoadNetwork, build_virtual_network  # noqa: E402
from pedsafe.risk.network_field import build_network_risk_field  # noqa: E402
from pedsafe.risk.posterior import SensorModel  # noqa: E402
from pedsafe.risk.scoring import build_risk_field  # noqa: E402
from pedsafe.routing.dijkstra import (  # noqa: E402
    alpha_sweep, safest_within_detour, shortest_path,
)
from pedsafe.routing.robust import (  # noqa: E402
    lowest_cvar_within_detour, risk_averse_candidates,
)
from pedsafe.taxonomy import UCF_CRIME_CLASSES  # noqa: E402


def _ts(s: str) -> float:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()


# -- smoke-mode fabrication (clearly labelled) --------------------------------

def _smoke_incidents(net: RoadNetwork, t0: float, t1: float, seed: int):
    rng = random.Random(seed)
    xs = [n.x for n in net.nodes.values()]
    ys = [n.y for n in net.nodes.values()]
    hot = [(rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
           for _ in range(6)]
    classes = [c for c in UCF_CRIME_CLASSES if c != "Normal"]
    out = []
    for i in range(1500):
        hx, hy = rng.choice(hot) if rng.random() < 0.7 else (
            rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        x, y = hx + rng.gauss(0, 80), hy + rng.gauss(0, 80)
        lat, lng = unproject_xy(net, x, y)
        c = rng.choice(classes)
        out.append(CrimeIncident(lat=lat, lng=lng, timestamp=rng.uniform(t0, t1),
                                 category=c, mapped_class=c, source="SMOKE",
                                 incident_id=f"smoke{i}"))
    return out


def _smoke_bank(seed: int):
    rng = np.random.default_rng(seed)
    n, per = len(UCF_CRIME_CLASSES), 60
    labels = np.repeat(np.arange(n), per)
    logits = rng.normal(0, 1.0, size=(len(labels), n))
    logits[np.arange(len(labels)), labels] += 1.8
    return ClipBank.from_arrays(softmax(logits), labels, UCF_CRIME_CLASSES,
                                source_split="test(SMOKE)"), logits, labels


# -- main ----------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--network")
    ap.add_argument("--incidents")
    ap.add_argument("--lat-col", default="latitude")
    ap.add_argument("--lng-col", default="longitude")
    ap.add_argument("--date-col", default="date")
    ap.add_argument("--category-col", default="category")
    ap.add_argument("--clip-bank")
    ap.add_argument("--calibration")
    ap.add_argument("--t-start"), ap.add_argument("--t-split"), ap.add_argument("--t-end")
    ap.add_argument("--camera-fraction", type=float, default=0.10)
    ap.add_argument("--radius-m", type=float, default=60.0)
    ap.add_argument("--window-hours", type=float, default=6.0)
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--detour-pct", type=float, default=25.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scenarios", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "outputs/evaluation/uncertainty"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        net = build_virtual_network()
        t0, t2 = 1_750_000_000.0, 1_750_000_000.0 + 60 * 86400
        t1 = t0 + 45 * 86400
        incidents = _smoke_incidents(net, t0, t2, 7)
        bank, logits, labels = _smoke_bank(7)
        from pedsafe.detection.calibration import fit_calibration
        calib = fit_calibration(logits[::2], labels[::2], UCF_CRIME_CLASSES,
                                split_name="validation(SMOKE)")
        args.pairs = min(args.pairs, 40)
        args.seeds = args.seeds[:2]
        print("!! SMOKE MODE: fabricated incidents and clip bank. "
              "Numbers are meaningless. !!\n")
    else:
        need = [args.network, args.incidents, args.clip_bank, args.t_start,
                args.t_split, args.t_end]
        if not all(need):
            ap.error("real mode needs --network --incidents --clip-bank "
                     "--t-start --t-split --t-end (or use --smoke)")
        net = RoadNetwork.load(args.network)
        incidents = load_incidents_csv(args.incidents, lat_col=args.lat_col,
                                       lng_col=args.lng_col, date_col=args.date_col,
                                       category_col=args.category_col)
        bank = ClipBank.load(args.clip_bank)
        calib = (CalibrationArtifact.load(args.calibration) if args.calibration
                 else CalibrationArtifact.identity(UCF_CRIME_CLASSES))
        t0, t1, t2 = _ts(args.t_start), _ts(args.t_split), _ts(args.t_end)

    rcfg = RiskConfig()
    sensor = SensorModel.from_artifact(calib, UncertaintyConfig().prior_normal_share)
    results = {"BANNER": SIMULATED_COUPLING_BANNER, "smoke": args.smoke,
               "calibration": calib.metrics, "runs": []}
    h3_base, h3_prop, pvals = [], [], {}

    for seed in args.seeds:
        run = {"seed": seed}
        variants = {
            "proposed": dict(),
            "shuffled_evidence": dict(shuffle_evidence=True),
            "degraded_T3": dict(degrade_temperature=3.0),
        }
        for vname, kw in variants.items():
            bm = build_benchmark(net, incidents, bank, t0, t1, t2,
                                 camera_fraction=args.camera_fraction,
                                 radius_m=args.radius_m,
                                 window_hours=args.window_hours, seed=seed, **kw)
            attach_cameras(net, bm.cameras)
            cam_ids = [c.id for c in bm.cameras]
            now = t1
            legacy = build_risk_field(net, bm.detections, cfg=rcfg, now=now)
            fields = {
                "posterior_network": build_network_risk_field(
                    net, bm.detections, sensor, rcfg,
                    UncertaintyConfig(distance="network", n_scenarios=args.scenarios,
                                      seed=seed), now=now),
                "posterior_euclidean": build_network_risk_field(
                    net, bm.detections, sensor, rcfg,
                    UncertaintyConfig(distance="euclidean", n_scenarios=args.scenarios,
                                      seed=seed), now=now),
            }
            # --- H1 --------------------------------------------------------
            labels_ = camera_window_labels(net, cam_ids, bm.test_incidents, t1, t2,
                                           args.window_hours, args.radius_m)
            f_net = fields["posterior_network"]
            h1 = {
                "posterior": camera_window_calibration(
                    {c: p.p_crime for c, p in f_net.posteriors.items()
                     if p.is_observed}, labels_),
                "raw_confidence": camera_window_calibration(
                    raw_confidence_rate(bm.detections), labels_),
                # Constant baseline: the fit-period incident-window rate for
                # every camera. If the posterior cannot beat this, its H1 gain
                # is base-rate calibration, not camera-specific evidence.
                "constant_fit_rate": camera_window_calibration(
                    {c: bm.meta["n_windows_with_incident"] / max(1, len(cam_ids)
                        * math.ceil((t1 - t0) / (args.window_hours * 3600)))
                     for c in cam_ids}, labels_),
            }
            v = {"meta": bm.meta, "H1": h1}
            if vname == "proposed":
                # --- H3 / N7 ---------------------------------------------
                pairs = sample_pairs(net, args.pairs, seed=seed)
                rows = []
                for s, t in pairs:
                    sp = shortest_path(net, s, t, f_net)
                    if sp is None:
                        continue
                    exp_routes = alpha_sweep(net, f_net, s, t)
                    exp_pick = safest_within_detour(exp_routes, sp, args.detour_pct)
                    cands = risk_averse_candidates(net, f_net, s, t, k_shortest=3)
                    ra = lowest_cvar_within_detour(cands, sp.length_m, args.detour_pct)
                    ra_route = ra.route if ra else sp
                    leg_pick = safest_within_detour(alpha_sweep(net, legacy, s, t),
                                                    shortest_path(net, s, t, legacy),
                                                    args.detour_pct)
                    summ = f_net.route_risk_summary(ra_route)
                    rows.append({
                        "pair": [s, t],
                        "realised": {
                            "shortest": realised_exposure(net, sp, bm.test_incidents),
                            "legacy_expected": realised_exposure(net, leg_pick, bm.test_incidents),
                            "expected_risk": realised_exposure(net, exp_pick, bm.test_incidents),
                            "risk_averse": realised_exposure(net, ra_route, bm.test_incidents),
                        },
                        "realised_total_ra": realised_exposure(
                            net, ra_route, bm.test_incidents, per_km=False),
                        "detour_pct": {
                            "expected_risk": (exp_pick.length_m / sp.length_m - 1) * 100,
                            "risk_averse": (ra_route.length_m / sp.length_m - 1) * 100,
                        },
                        "pred": summ,
                    })
                if rows:
                    half = len(rows) // 2
                    scale = fit_exposure_scale(
                        [r["pred"]["mean"] for r in rows[:half]],
                        [r["realised_total_ra"] for r in rows[:half]])
                    cov = interval_coverage(
                        [r["pred"]["q10"] for r in rows[half:]],
                        [r["pred"]["q90"] for r in rows[half:]],
                        [r["realised_total_ra"] for r in rows[half:]], scale)
                    b = [r["realised"]["expected_risk"] for r in rows]
                    p = [r["realised"]["risk_averse"] for r in rows]
                    h3_base += b
                    h3_prop += p
                    v["H3"] = {
                        "n_pairs": len(rows),
                        "worst_decile": {k: worst_decile_mean(
                            [r["realised"][k] for r in rows])
                            for k in rows[0]["realised"]},
                        "mean_detour_pct": {k: float(np.mean(
                            [r["detour_pct"][k] for r in rows]))
                            for k in rows[0]["detour_pct"]},
                        "paired_risk_averse_vs_expected": paired_test(b, p),
                    }
                    v["N7_interval_coverage_q10_q90"] = {**cov, "scale": scale,
                        "note": "nominal 80%; scale fitted on first half of pairs"}
                    (out / f"pairs_seed{seed}.json").write_text(json.dumps(rows, indent=1))
            run[vname] = v
            # detach benchmark cameras before the next variant
            for c in cam_ids:
                net.cameras.pop(c, None)
        results["runs"].append(run)
        h = run["proposed"]["H1"]
        print(f"seed {seed}: H1 Brier/AUC  posterior "
              f"{h['posterior']['brier']:.4f}/{h['posterior']['auc']:.3f}  raw "
              f"{h['raw_confidence']['brier']:.4f}/{h['raw_confidence']['auc']:.3f}  "
              f"constant {h['constant_fit_rate']['brier']:.4f}/"
              f"{h['constant_fit_rate']['auc']:.3f}  | shuffled posterior AUC "
              f"{run['shuffled_evidence']['H1']['posterior']['auc']:.3f}")

    if h3_base:
        pooled = paired_test(h3_base, h3_prop)
        pvals["H3_pooled"] = pooled.get("p_value", 1.0)
        results["H3_pooled"] = pooled
        results["holm_adjusted"] = holm(pvals)
    (out / "uncertainty_results.json").write_text(json.dumps(results, indent=2,
                                                             default=float))
    print(f"\nResults -> {out / 'uncertainty_results.json'}")
    print(SIMULATED_COUPLING_BANNER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
