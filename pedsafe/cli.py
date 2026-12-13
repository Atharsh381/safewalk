"""
Command-line interface.

    python -m pedsafe.cli demo                       run the whole pipeline
    python -m pedsafe.cli route --src N0000 --dst N1111
    python -m pedsafe.cli map                        build the HTML map
    python -m pedsafe.cli rubric                     print the severity table
    python -m pedsafe.cli network --save net.json    generate a road network

Training and inference have their own entry points, because they need the
PyTorch half of the system and a dataset:

    python -m pedsafe.detection.train    --data data/raw/UCF_Crime
    python -m pedsafe.detection.evaluate --checkpoint outputs/models/best.pt \\
                                         --splits outputs/models/splits.json
    python -m pedsafe.detection.infer    --checkpoint outputs/models/best.pt \\
                                         --registry configs/cameras.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Config, load_config
from .network.graph import RoadNetwork, build_virtual_network
from .risk.scoring import build_risk_field
from .risk.simulate import assign_profiles, simulate_detections
from .routing.recommender import recommend
from .taxonomy import rubric_as_rows
from .timeref import add_now_argument, parse_now
from .viz.render import save_html


def _load_world(args, cfg: Config):
    """Build (or load) the network and the detection stream."""
    now = parse_now(getattr(args, "now", None))
    if getattr(args, "network", None):
        net = RoadNetwork.load(args.network)
    else:
        net = build_virtual_network(cfg.network)

    if getattr(args, "detections", None):
        from .detection.infer import load_detections

        detections = load_detections(args.detections)
        simulated = False
    else:
        detections = simulate_detections(
            net, days=args.days, seed=args.seed,
            profiles=assign_profiles(net, seed=args.seed), now=now,
        )
        simulated = True

    risk = build_risk_field(net, detections, cfg.risk, now=now)
    return net, detections, risk, simulated, now


def cmd_route(args) -> int:
    cfg = load_config(args.config)
    net, _dets, risk, simulated, now = _load_world(args, cfg)

    if args.alpha is not None:
        cfg.routing.alpha = args.alpha
    if args.max_edge_risk is not None:
        cfg.routing.max_edge_risk = args.max_edge_risk

    nodes = sorted(net.nodes)
    src = args.src or nodes[0]
    dst = args.dst or nodes[-1]

    rec = recommend(
        net, risk, src, dst, cfg.routing,
        strategy=args.strategy, max_detour_pct=args.max_detour_pct, now=now,
    )
    if simulated:
        print("*** detections are SIMULATED — not model results ***\n")
    rec.print_report()

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rec.to_dict(), indent=2))
        print(f"\nJSON -> {args.json}")
    if args.html:
        save_html(args.html, net, risk, rec, cfg=cfg.viz,
                  simulated=simulated, now=now)
        print(f"Map  -> {args.html}")
    return 0


def cmd_map(args) -> int:
    args.html = args.out
    args.json = None
    return cmd_route(args)


def cmd_network(args) -> int:
    cfg = load_config(args.config)
    net = build_virtual_network(cfg.network)
    print(net.summary())
    if args.save:
        net.save(args.save)
        print(f"\nSaved -> {args.save}")
    return 0


def cmd_rubric(args) -> int:
    print("Pedestrian severity rubric")
    print("=" * 74)
    print(f"{'class':<16}{'weight':>8}   rationale")
    print("-" * 74)
    for name, weight, rationale in rubric_as_rows():
        first = True
        words, line = rationale.split(), ""
        for w in words:
            if len(line) + len(w) + 1 > 48:
                prefix = f"{name:<16}{weight:>8.2f}   " if first else " " * 27
                print(prefix + line)
                first, line = False, w
            else:
                line = f"{line} {w}".strip()
        if line:
            prefix = f"{name:<16}{weight:>8.2f}   " if first else " " * 27
            print(prefix + line)
        print()
    return 0


def cmd_demo(args) -> int:
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[1] / "scripts" / "demo_end_to_end.py"
    return subprocess.call([sys.executable, str(script)])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pedsafe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def add_world_args(p):
        p.add_argument("--config", default=None)
        p.add_argument("--network", default=None, help="network JSON")
        p.add_argument("--detections", default=None,
                       help="detections JSON; omit to simulate")
        p.add_argument("--days", type=float, default=21.0)
        p.add_argument("--seed", type=int, default=12)
        add_now_argument(p)

    p = sub.add_parser("route", help="recommend and explain a route")
    add_world_args(p)
    p.add_argument("--src", default=None)
    p.add_argument("--dst", default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--max-edge-risk", type=float, default=None)
    p.add_argument("--strategy", default="knee",
                   choices=["knee", "alpha", "detour_budget"])
    p.add_argument("--max-detour-pct", type=float, default=30.0)
    p.add_argument("--html", default=None)
    p.add_argument("--json", default=None)
    p.set_defaults(func=cmd_route)

    p = sub.add_parser("map", help="render the HTML map")
    add_world_args(p)
    p.add_argument("--src", default=None)
    p.add_argument("--dst", default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--max-edge-risk", type=float, default=None)
    p.add_argument("--strategy", default="knee",
                   choices=["knee", "alpha", "detour_budget"])
    p.add_argument("--max-detour-pct", type=float, default=30.0)
    p.add_argument("--out", default="outputs/routes/map.html")
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("network", help="generate a virtual road network")
    p.add_argument("--config", default=None)
    p.add_argument("--save", default=None)
    p.set_defaults(func=cmd_network)

    p = sub.add_parser("rubric", help="print the crime severity rubric")
    p.set_defaults(func=cmd_rubric)

    p = sub.add_parser("demo", help="run the full end-to-end demo")
    p.set_defaults(func=cmd_demo)

    return ap


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
