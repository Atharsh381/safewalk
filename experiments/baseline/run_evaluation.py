#!/usr/bin/env python3
"""
Run the risk-model and routing evaluations and write everything the report needs.

    python experiments/baseline/run_evaluation.py

Outputs into outputs/evaluation/:
    risk_eval.json            predictive AUC, PAI, hit rates
    risk_sensitivity.csv      AUC across half-life x influence-radius
    routing_eval.json         full per-journey results
    routing_eval.csv          the same as a table
    alpha_curve.csv           mean trade-off at each alpha
    tradeoff_curve.png        the figure for the report
    evaluation_report.txt     everything above in readable form

With `--simulated` (the default while the detector is still training) the
numbers describe the SYSTEM'S BEHAVIOUR on a synthetic city, not its accuracy
on real data. The risk and routing results are still meaningful as engineering
evidence -- they show the router genuinely trades distance for safety, and
that the risk model's predictive structure is real rather than an artefact --
but every table must be labelled as simulated in the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pedsafe.config import Config, load_config
from pedsafe.evaluation.risk_eval import (
    evaluate_risk_model,
    save_evaluation as save_risk,
    sensitivity_analysis,
)
from pedsafe.evaluation.routing_eval import (
    alpha_response_curve,
    evaluate_routing,
    save_csv,
    save_evaluation as save_routing,
)
from pedsafe.network.graph import build_virtual_network
from pedsafe.risk.scoring import build_risk_field
from pedsafe.risk.simulate import assign_profiles, simulate_detections
from pedsafe.timeref import add_now_argument, parse_now


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--detections", default=None,
                    help="detections JSON from pedsafe.detection.infer; "
                         "omit to use the simulator")
    ap.add_argument("--network", default=None,
                    help="network JSON; omit to generate from config")
    ap.add_argument("--pairs", type=int, default=80)
    ap.add_argument("--days", type=float, default=35.0)
    ap.add_argument("--holdout-days", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", default="outputs/evaluation")
    ap.add_argument("--skip-sensitivity", action="store_true")
    add_now_argument(ap)
    args = ap.parse_args()

    now = parse_now(args.now)

    cfg: Config = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # -- inputs -----------------------------------------------------------
    if args.network:
        from pedsafe.network.graph import RoadNetwork

        net = RoadNetwork.load(args.network)
    else:
        net = build_virtual_network(cfg.network)

    simulated = args.detections is None
    if simulated:
        detections = simulate_detections(
            net, days=args.days, seed=args.seed,
            profiles=assign_profiles(net, seed=args.seed), now=now,
        )
    else:
        from pedsafe.detection.infer import load_detections

        detections = load_detections(args.detections)

    risk = build_risk_field(net, detections, cfg.risk, now=now)

    header = [
        "PEDSAFE EVALUATION",
        "=" * 42,
        f"network     : {len(net.nodes)} intersections, {len(net.edges)} "
        f"segments, {len(net.cameras)} cameras",
        f"detections  : {len(detections):,} rows "
        f"({'SIMULATED' if simulated else args.detections})",
        "",
    ]
    if simulated:
        header.insert(
            2,
            "*** DETECTIONS ARE SIMULATED — these numbers describe system "
            "behaviour, not model accuracy. Label every table accordingly. ***",
        )
    print("\n".join(header))

    sections = ["\n".join(header)]

    # -- risk model -------------------------------------------------------
    risk_eval = evaluate_risk_model(
        net, detections, cfg.risk, holdout_days=args.holdout_days, now=now
    )
    print(risk_eval.report())
    print()
    sections.append(risk_eval.report())
    save_risk(out / "risk_eval.json", risk_eval)

    if not args.skip_sensitivity:
        print("Running sensitivity sweep (half-life x influence radius) ...")
        rows = sensitivity_analysis(
            net, detections, cfg.risk, holdout_days=args.holdout_days
        )
        if rows:
            with open(out / "risk_sensitivity.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            aucs = [r["auc"] for r in rows if r["auc"] == r["auc"]]
            if aucs:
                line = (
                    f"  sensitivity: AUC ranges {min(aucs):.3f}–{max(aucs):.3f} "
                    f"across {len(rows)} parameter combinations "
                    f"(spread {max(aucs) - min(aucs):.3f})"
                )
                print(line)
                sections.append(line)
        print()

    # -- routing ----------------------------------------------------------
    routing_eval = evaluate_routing(
        net, risk, n_pairs=args.pairs, cfg=cfg.routing, strategy="knee"
    )
    print(routing_eval.report())
    sections.append(routing_eval.report())
    save_routing(out / "routing_eval.json", routing_eval)
    save_csv(out / "routing_eval.csv", routing_eval)

    # -- alpha curve ------------------------------------------------------
    curve = alpha_response_curve(net, risk, n_pairs=min(args.pairs, 40))
    with open(out / "alpha_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)

    curve_lines = [
        "",
        "ALPHA RESPONSE CURVE",
        "=" * 42,
        f"  {'alpha':>6}{'lambda':>8}{'+dist %':>10}{'-risk %':>10}"
        f"{'-peak %':>10}{'routes changed':>16}",
    ]
    for r in curve:
        lam = "inf" if r["lambda"] == float("inf") else f"{r['lambda']:.2f}"
        curve_lines.append(
            f"  {r['alpha']:>6.2f}{lam:>8}"
            f"{r['mean_distance_overhead_pct']:>10.1f}"
            f"{r['mean_exposure_reduction_pct']:>10.1f}"
            f"{r['mean_peak_reduction_pct']:>10.1f}"
            f"{r['pct_routes_changed']:>15.0f}%"
        )
    print("\n".join(curve_lines))
    sections.append("\n".join(curve_lines))

    try:
        _plot_curve(curve, out / "tradeoff_curve.png")
        print(f"\nTrade-off figure -> {out / 'tradeoff_curve.png'}")
    except Exception as exc:
        print(f"[warn] could not render the trade-off figure: {exc}")

    (out / "evaluation_report.txt").write_text("\n\n".join(sections))
    print(f"\nAll results -> {out}/")
    return 0


def _plot_curve(curve, path: Path) -> None:
    """Risk removed against distance paid, as alpha varies.

    A single line, so no legend box is needed -- the axis labels and title name
    the quantities. Points are annotated selectively (not every point) with
    their alpha, which is the parameter a reader wants to locate on the curve.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["mean_distance_overhead_pct"] for r in curve]
    ys = [r["mean_exposure_reduction_pct"] for r in curve]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(xs, ys, "-", color="#199e70", linewidth=2, zorder=2)
    ax.plot(xs, ys, "o", color="#199e70", markersize=6,
            markeredgecolor="white", markeredgewidth=1.4, zorder=3)

    for i, r in enumerate(curve):
        if i % 2 == 0 or i == len(curve) - 1:
            ax.annotate(
                f"α={r['alpha']:.2f}", (xs[i], ys[i]),
                textcoords="offset points", xytext=(7, -11),
                fontsize=8, color="#52514e",
            )

    ax.set_xlabel("Extra distance walked (%)")
    ax.set_ylabel("Crime-risk exposure removed (%)")
    ax.set_title("Safety bought per unit of distance paid", fontsize=11)
    ax.grid(True, linewidth=0.5, color="#e1e0d9", zorder=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
