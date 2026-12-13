#!/usr/bin/env python3
"""
Run the routing application.

    python app/serve.py --city data/cities/koramangala.json

Then open http://127.0.0.1:8000

No API key is needed. By default the map is drawn on OpenStreetMap tiles, so
the basemap is the real city -- real roads, real junctions, real place and
landmark labels -- with the risk layer and the routes on top. Leaflet itself
is vendored in app/webapp/vendor/, so nothing is fetched from a CDN; only the
tile images come off the network.

If GOOGLE_MAPS_API_KEY is set (environment variable, or a .env file in the
project root -- never in source) the app uses Google Maps instead.

With no internet at all, the frontend falls back to a built-in renderer that
draws the street network itself from the scored graph. Routing, risk scores
and hotspots work identically in every case; only the backdrop changes.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", required=True, help="city bundle from build_city.py")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--engine", choices=("legacy", "network"), default=None,
                    help="risk engine: legacy (baseline) or network (Dirichlet "
                         "posteriors + NetworkRiskField, incremental live "
                         "updates, 'no data' map layer). Default: the city "
                         "bundle's config (uncertainty.engine, normally legacy)")
    ap.add_argument("--background", choices=("uniform", "coverage_weighted"),
                    default=None,
                    help="network engine: how the unobserved background enters "
                         "observed edges (see README 'Switching')")
    live = ap.add_argument_group("live mode")
    live.add_argument("--live", action="store_true",
                      help="SIMULATED LIVE: replay the city's recorded model "
                           "detections as if arriving now; the map updates itself")
    live.add_argument("--speed", type=float, default=60.0,
                      help="simulated seconds per real second (default 60)")
    live.add_argument("--refresh", type=float, default=5.0,
                      help="seconds between risk-map rebuilds (default 5)")
    live.add_argument("--window-hours", type=float, default=6.0,
                      help="keep only the last N simulated hours of evidence")
    live.add_argument("--half-life-hours", type=float, default=None,
                      help="DEMO setting: faster decay so it is visible "
                           "(default: the config half-life, 7 days)")
    live.add_argument("--spread", action="store_true",
                      help="start each replayed video at a random offset")
    live.add_argument("--stream", action="append", default=[], metavar="CAM=URL",
                      help="REAL stream for a camera id (RTSP URL, webcam index "
                           "or file); repeatable. Needs --checkpoint; forces speed 1")
    live.add_argument("--checkpoint", default=None, help="trained detector for --stream")
    live.add_argument("--calibration", default=None, help="calibration.json for --stream")
    args = ap.parse_args()
    if (args.live or args.stream) and args.reload:
        ap.error("--reload cannot be combined with live mode (it restarts the process)")

    city_path = Path(args.city)
    if not city_path.exists():
        print(f"City bundle not found: {city_path}\n"
              f"Build one first:\n  python tools/build_city.py --area koramangala")
        return 1

    os.environ["PEDSAFE_CITY"] = str(city_path.resolve())

    import uvicorn
    from pedsafe.api.server import load_city

    city = load_city(city_path)
    if args.engine or args.background:
        from dataclasses import replace

        u = city.config.uncertainty
        city.config.uncertainty = replace(
            u, engine=args.engine or u.engine, background=args.background or u.background)
        city.rebuild_risk()
        city.risk.all_edge_risks()
    print(f"  Risk engine: {city.config.uncertainty.engine}"
          + (f" (background: {city.config.uncertainty.background})"
             if city.config.uncertainty.engine == "network" else ""))

    if args.live or args.stream:
        from pedsafe.api.server import enable_live
        from pedsafe.live import LiveEngine, VideoStreamSource, simulated_live, torch_classifier

        if args.stream:
            if not args.checkpoint:
                ap.error("--stream needs --checkpoint (a trained detector)")
            from pedsafe.detection.infer import VideoDetector
            T = 1.0
            if args.calibration:
                from pedsafe.detection.calibration import CalibrationArtifact
                T = CalibrationArtifact.load(args.calibration).temperature
            det = VideoDetector(args.checkpoint, temperature=T)
            clf = torch_classifier(det)
            srcs = []
            for spec in args.stream:
                cam, _, url = spec.partition("=")
                if cam not in city.network.cameras:
                    ap.error(f"--stream camera id {cam!r} is not in this city")
                srcs.append(VideoStreamSource(url, cam, clf,
                                              detection_threshold=det.cfg.detection_threshold))
            engine = LiveEngine(city, srcs, speed=1.0, refresh_s=args.refresh,
                                window_hours=args.window_hours,
                                half_life_hours=args.half_life_hours)
            print(f"  LIVE STREAMS: {len(srcs)} camera(s)")
        else:
            engine = simulated_live(city, speed=args.speed, refresh_s=args.refresh,
                                    window_hours=args.window_hours,
                                    half_life_hours=args.half_life_hours,
                                    spread_videos=args.spread)
            print(f"  SIMULATED LIVE: replay at {args.speed:g}x, map refresh every "
                  f"{args.refresh:g}s, window {args.window_hours:g} h")
        enable_live(engine.start())

    key = os.environ.get("GOOGLE_MAPS_API_KEY", "")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.strip().startswith("GOOGLE_MAPS_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    print("  Basemap:", "Google Maps (key found)" if key
          else "OpenStreetMap (no key needed)")
    print(f"\n  http://{args.host}:{args.port}\n")

    uvicorn.run("pedsafe.api.server:app", host=args.host, port=args.port,
                reload=args.reload, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
