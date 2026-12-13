#!/usr/bin/env python3
"""
End-to-end demonstration of the whole pipeline, in seconds, with no dataset.

    python experiments/baseline/demo_end_to_end.py

What it does, in the order of the problem statement's flow:

    (crime probability) -> risk score -> virtual road network
                        -> Dijkstra   -> explained safer route

The first stage -- UCF-Crime through the 3D-CNN -- is stood in for by the
simulator, because training takes hours and everything downstream is
independent of where the detections came from. Swap `simulate_detections` for
`pedsafe.detection.infer.detect_folder` and nothing else in this script
changes. That substitutability is the point: it is what makes the detector
replaceable and the rest of the system testable today.

EVERY NUMBER THIS SCRIPT PRINTS IS FROM SIMULATED DETECTIONS and must not
appear in the report as a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pedsafe.config import Config, load_config
from pedsafe.network.graph import build_virtual_network
from pedsafe.risk.scoring import build_risk_field
from pedsafe.risk.simulate import (
    assign_profiles,
    simulate_detections,
    simulation_summary,
)
from pedsafe.routing.recommender import recommend
from pedsafe.timeref import add_now_argument, parse_now
from pedsafe.viz.render import save_html


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to a YAML config")
    ap.add_argument("--source", default=None, help="source node id")
    ap.add_argument("--target", default=None, help="target node id")
    ap.add_argument("--days", type=float, default=21.0)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument(
        "--strategy", default="knee",
        choices=["knee", "alpha", "detour_budget"],
    )
    ap.add_argument("--max-detour-pct", type=float, default=30.0)
    ap.add_argument("--out", default="outputs/routes")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument(
        "--html", action="store_true",
        help="also write a standalone HTML map. Off by default: the browser "
             "app (app/serve.py) is the interface, and a stale HTML file "
             "on disk is the easiest way to read a number that is no longer "
             "true.",
    )
    add_now_argument(ap)
    args = ap.parse_args()

    now = parse_now(args.now)
    cfg: Config = load_config(args.config)

    # -- 1. the city ------------------------------------------------------
    print("[1/5] Building virtual road network ...")
    net = build_virtual_network(cfg.network)
    print(net.summary())

    # -- 2. the detections (stand-in for the 3D-CNN) ----------------------
    print(f"\n[2/5] Simulating {args.days:.0f} days of detections ...")
    profiles = assign_profiles(net, seed=args.seed)
    detections = simulate_detections(
        net, days=args.days, seed=args.seed, profiles=profiles, now=now
    )
    n_crime = sum(1 for d in detections if d.is_crime)
    n_clips = sum(d.count for d in detections)
    print(
        f"      {len(detections):,} rows representing {n_clips:,} clips; "
        f"{n_crime:,} crime detections"
    )
    if not args.quiet:
        print()
        print(simulation_summary(net, profiles))

    # -- 3. the risk field ------------------------------------------------
    print("\n[3/5] Scoring risk ...")
    risk = build_risk_field(net, detections, cfg.risk, now=now)
    stats = risk.stats()
    print(
        f"      edge risk: min {stats['min_edge_risk']:.3f} · "
        f"median {stats['median_edge_risk']:.3f} · "
        f"p90 {stats['p90_edge_risk']:.3f} · max {stats['max_edge_risk']:.3f}"
    )
    print("      worst locations:")
    for cam_id, cr in risk.hotspots(5):
        print(
            f"        {cam_id}  {net.cameras[cam_id].name:<22} "
            f"risk {cr.risk:.3f}  ({cr.n_detections:3d} detections, "
            f"mainly {cr.dominant_crime()})"
        )

    # -- 4. routing -------------------------------------------------------
    node_ids = sorted(net.nodes)
    source = args.source or node_ids[0]
    target = args.target or node_ids[-1]
    print(f"\n[4/5] Routing {source} -> {target} (strategy: {args.strategy}) ...")
    rec = recommend(
        net, risk, source, target, cfg.routing,
        strategy=args.strategy, max_detour_pct=args.max_detour_pct, now=now,
    )
    print()
    rec.print_report()

    # -- 5. outputs -------------------------------------------------------
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"route_{source}_{target}.json"
    json_path.write_text(json.dumps(rec.to_dict(), indent=2), encoding="utf-8")
    net_path = out_dir / "network.json"
    net.save(net_path)

    written = [json_path, net_path]
    if args.html:
        html_path = out_dir / f"route_{source}_{target}.html"
        save_html(
            html_path, net, risk, rec,
            cfg=cfg.viz,
            title="Pedestrian safety routing",
            simulated=True, now=now,
        )
        written.insert(0, html_path)

    print(f"\n[5/5] Wrote:")
    for p in written:
        print(f"      {p}")
    if not args.html:
        print("\n      For the map, run the app on the real Bengaluru network:")
        print("        python app/serve.py --city data/cities/bengaluru.json")
        print("      then open http://127.0.0.1:8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
