#!/usr/bin/env python3
"""
Assemble a real city into a routable bundle. Run this before serving the app.

    # simplest: real Bengaluru streets, cameras at real junctions
    python tools/build_city.py --area koramangala

    # with your trained model's detections
    python tools/build_city.py --area koramangala \
        --detections outputs/detections.json

    # with real recorded crime data as well
    python tools/build_city.py --area koramangala \
        --detections outputs/detections.json \
        --crime-csv data/raw/bengaluru_crime.csv \
        --crime-lat-col latitude --crime-lng-col longitude \
        --crime-date-col date --crime-category-col category

    # any point on earth
    python tools/build_city.py --point 12.9352,77.6245 --radius 2000

The output is a single self-contained JSON. Hand it to anyone and they can
reproduce every route with no internet, no API key and no dataset.

WITHOUT --detections OR --crime-csv the bundle falls back to SIMULATED
detections so the app is runnable immediately. It is labelled as simulated
everywhere it surfaces, and those numbers must never appear in the report as
results.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pedsafe.config import Config, load_config
from pedsafe.geo.cameras import assign_videos_to_cameras, deploy
from pedsafe.geo.city import City
from pedsafe.geo.crime_data import attach_historical, load_incidents_csv, mapping_report
from pedsafe.geo.osm import BENGALURU_AREAS, load_area, load_city
from pedsafe.timeref import add_now_argument, parse_now


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    where = ap.add_argument_group("where")
    where.add_argument("--area", choices=sorted(BENGALURU_AREAS),
                       help="a named Bengaluru study area")
    where.add_argument("--point", help="lat,lng centre of a custom area")
    where.add_argument("--radius", type=float, default=2000.0,
                       help="radius in metres for --point (default 2000)")
    where.add_argument("--place", help='e.g. "Koramangala, Bengaluru, India"')
    where.add_argument("--refresh", action="store_true",
                       help="re-download even if cached")
    where.add_argument("--demo-network", action="store_true",
                       help="skip OpenStreetMap and generate a street grid at "
                            "the target coordinates. Works offline in under a "
                            "second so you can exercise the app immediately. "
                            "Coordinates are real; the STREETS are generated, "
                            "and everything that displays it says so. Never "
                            "use this for reported results.")

    cams = ap.add_argument_group("cameras")
    cams.add_argument("--cameras", type=int, default=40)
    cams.add_argument("--camera-csv", default=None,
                      help="real surveyed camera positions (lat,lng,name)")
    cams.add_argument("--camera-seed", type=int, default=7)

    ev = ap.add_argument_group("evidence")
    ev.add_argument("--detections", default=None,
                    help="detections JSON from pedsafe.detection.infer")
    ev.add_argument("--crime-csv", default=None,
                    help="real recorded crime incidents")
    ev.add_argument("--crime-lat-col", default="latitude")
    ev.add_argument("--crime-lng-col", default="longitude")
    ev.add_argument("--crime-date-col", default="date")
    ev.add_argument("--crime-category-col", default="category")
    ev.add_argument("--crime-cell-m", type=float, default=150.0,
                    help="grid resolution for binning incidents (default 150 m)")
    ev.add_argument("--simulate-days", type=float, default=21.0,
                    help="days of simulated detections when no real evidence")

    out = ap.add_argument_group("output")
    out.add_argument("--config", default=None)
    out.add_argument("--out", default=None, help="output path for the bundle")
    add_now_argument(ap)
    args = ap.parse_args()

    if not any([args.area, args.point, args.place]):
        ap.error("Give one of --area, --point or --place")

    cfg: Config = load_config(args.config)
    now = parse_now(args.now) or datetime.now(timezone.utc).timestamp()

    # -- 1. real streets ---------------------------------------------------
    print("[1/5] Road network")
    if args.demo_network:
        from pedsafe.geo.osm import demo_network_at

        if args.area:
            spec = BENGALURU_AREAS[args.area]
            centre, rad, label, slug = (
                spec["point"], spec["radius_m"], spec["label"] + " [DEMO STREETS]",
                args.area + "_demo",
            )
        elif args.point:
            lat, lng = (float(v) for v in args.point.split(","))
            centre, rad = (lat, lng), args.radius
            label, slug = f"{lat:.4f}, {lng:.4f} [DEMO STREETS]", "point_demo"
        else:
            ap.error("--demo-network needs --area or --point, not --place")
        net = demo_network_at(*centre, radius_m=rad)
    elif args.area:
        net = load_area(args.area, refresh=args.refresh)
        label = BENGALURU_AREAS[args.area]["label"]
        slug = args.area
    elif args.point:
        lat, lng = (float(v) for v in args.point.split(","))
        net = load_city(point=(lat, lng), radius_m=args.radius, refresh=args.refresh)
        label = f"{lat:.4f}, {lng:.4f} (r={args.radius:.0f} m)"
        slug = f"point_{lat:.4f}_{lng:.4f}"
    else:
        net = load_city(place=args.place, refresh=args.refresh)
        label = args.place
        slug = "".join(c if c.isalnum() else "_" for c in args.place)[:40].lower()

    if not net.is_real:
        print("  !! network has no real coordinates — is this a synthetic cache?")

    # -- 2. cameras --------------------------------------------------------
    print("\n[2/5] Cameras")
    cameras = deploy(
        net, n_cameras=args.cameras, camera_csv=args.camera_csv,
        seed=args.camera_seed,
    )

    # -- 3. evidence -------------------------------------------------------
    print("\n[3/5] Evidence")
    detections = []
    has_model = has_hist = simulated = False
    deployment = None

    if args.detections:
        from pedsafe.detection.infer import load_detections

        model_dets = load_detections(args.detections)
        known = {c.id for c in cameras}
        kept = [d for d in model_dets if d.camera_id in known]
        dropped = len(model_dets) - len(kept)
        detections.extend(kept)
        has_model = True
        print(f"  model detections: {len(kept):,} kept"
              + (f", {dropped:,} dropped (unknown camera id)" if dropped else ""))
        if dropped and not kept:
            print("  !! every detection referenced an unknown camera. The camera")
            print("     ids in your detections JSON must match those built here.")
            print("     Build the city first, then run inference against its")
            print("     camera registry — see README §12.")
        videos = sorted({d.video for d in kept if d.video})
        if videos:
            deployment = assign_videos_to_cameras(
                cameras, videos, area_label=label,
                placement_mode="file" if args.camera_csv else "intersections",
            )

    if args.crime_csv:
        incidents = load_incidents_csv(
            args.crime_csv,
            lat_col=args.crime_lat_col, lng_col=args.crime_lng_col,
            date_col=args.crime_date_col, category_col=args.crime_category_col,
            default_timestamp=now,
        )
        print("\n  category mapping (put this table in your report):")
        for raw, mapped, n in mapping_report([i.category for i in incidents])[:12]:
            print(f"    {raw[:34]:<34} -> {mapped:<14} {n:>7,}")
        detections.extend(
            attach_historical(net, incidents, cell_size_m=args.crime_cell_m)
        )
        has_hist = True

    if not detections:
        from pedsafe.risk.simulate import assign_profiles, simulate_detections

        print("  no real evidence supplied — falling back to SIMULATED detections")
        print("  (the app will run, but every number is a test fixture)")
        detections = simulate_detections(
            net, days=args.simulate_days, seed=12,
            profiles=assign_profiles(net, seed=12), now=now,
        )
        simulated = True

    # -- 4. risk -----------------------------------------------------------
    print("\n[4/5] Risk field")
    city = City(
        network=net, detections=detections, config=cfg, label=label,
        reference_time=now, deployment=deployment,
        has_model_detections=has_model, has_historical=has_hist,
        simulated=simulated,
    )
    stats = city.risk.stats()
    print(
        f"  edge risk: min {stats['min_edge_risk']:.3f} · "
        f"median {stats['median_edge_risk']:.3f} · "
        f"p90 {stats['p90_edge_risk']:.3f} · max {stats['max_edge_risk']:.3f}"
    )
    print("  worst locations:")
    for cam_id, cr in city.risk.hotspots(5):
        cam = net.cameras[cam_id]
        lat, lng = net.camera_latlng(cam_id)
        print(
            f"    {cam_id:<16} {cam.name[:30]:<30} risk {cr.risk:.3f}  "
            f"({lat:.5f}, {lng:.5f})"
        )

    # -- 5. save -----------------------------------------------------------
    out_path = Path(args.out or f"data/cities/{slug}.json")
    city.save(out_path)
    print(f"\n[5/5] Saved bundle -> {out_path}  "
          f"({out_path.stat().st_size / 1e6:.1f} MB)")

    if deployment:
        dep_path = out_path.with_name(out_path.stem + "_deployment.json")
        deployment.save(dep_path)
        print(f"      assignment record -> {dep_path}")
        print()
        print(deployment.banner())

    print(f"\nServe it:\n  python app/serve.py --city {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
