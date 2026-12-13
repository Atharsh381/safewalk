#!/usr/bin/env python3
"""
E1 -- How do video-classifier errors propagate into pedestrian route decisions?

Research gap: safe-routing work (Galbrun et al. 2014, SafeRoute 2020,
OSRM-CCTV 2021, caption-based routing 2026) takes its risk input as given. No
study we found measures what a video crime classifier's errors do to the
routes people are told to walk. This experiment measures that, on the shipped
Bengaluru bundle, against ground truth.

Ground truth. Each of the 161 footage cameras holds one held-out UCF-Crime
video. For 106 of them the source class folder is known (the other 55 come
from a "Withheld" folder and are excluded from every condition). The video's
class is the ground truth.

Conditions (risk maps), all built with the SAME legacy risk engine:
  O        oracle: every clip of a video carries the video's true class
           (confidence 1), i.e. a perfect video-level classifier
  D@t      the shipped R3D-18 detections; crime clips below confidence t are
           treated as Normal (t = 0.60 is the shipped threshold)
  SHUF     D@0.60 evidence moved to the wrong cameras (random permutation):
           same amount of evidence, no spatial information
  BLIND    no video evidence: the router always returns the shortest route

Layouts. Layout 0 keeps the shipped camera positions. Layouts 1..K place the
106 videos at random distinct positions among all 921 real camera positions,
so results do not hinge on one arbitrary video-to-camera assignment.

Pairs. "near" pairs: two intersections ~450 m either side of a random footage
camera (trips where evidence can matter). "random" pairs: two intersections
1-3 km apart anywhere in the extract (typical trips).

Every route is recommended exactly as the web app does (detour budget 30%),
and every route's *true* exposure is scored on the ORACLE map.

    python experiments/e1_error_propagation/run.py --layouts 7 --near 70 --random 25
    python experiments/e1_error_propagation/analyze.py
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pedsafe.geo.city import City  # noqa: E402
from pedsafe.risk.scoring import RiskField, compute_camera_risks  # noqa: E402
from pedsafe.routing.dijkstra import shortest_path  # noqa: E402
from pedsafe.routing.recommender import recommend  # noqa: E402
from pedsafe.taxonomy import NORMAL_CLASS  # noqa: E402

THRESHOLDS = (0.6, 0.7, 0.8, 0.9)
HOT = 0.25  # the web app's hotspot-marker threshold


def load(city_path: Path):
    city = City.load(city_path)
    dep = json.loads((city_path.parent / "bengaluru_deployment.json").read_text())["assignments"]
    truth = {cid: v[0].split("/")[-2] for cid, v in dep.items() if v}
    known = {c: t for c, t in truth.items() if t != "Withheld"}
    dets = [d for d in city.detections if d.camera_id in known]
    return city, known, dets


def relabel(dets, placement, mode, known, thr=0.6, perm=None):
    out = []
    for d in dets:
        src = perm[d.camera_id] if perm else d.camera_id
        cam = placement[src]
        if mode == "oracle":
            t = known[d.camera_id]
            out.append(dataclasses.replace(d, camera_id=cam, crime_type=t,
                                           confidence=1.0, probs=None))
        elif d.is_crime and d.confidence < thr:
            out.append(dataclasses.replace(d, camera_id=cam, crime_type=NORMAL_CLASS,
                                           confidence=1.0, probs=None))
        else:
            out.append(dataclasses.replace(d, camera_id=cam, probs=None))
    return out


def field(city, dets):
    cr = compute_camera_risks(dets, cfg=city.config.risk, now=city.reference_time,
                              known_cameras=city.network.cameras.keys())
    return RiskField(network=city.network, camera_risks=cr, cfg=city.config.risk)


def exposure(f: RiskField, route) -> float:
    return sum(L * f.edge_risk(i) for i, L in zip(route.edge_indices, route.edge_lengths))


def sample_pairs(city, cams, n_near, n_rand, rng):
    net = city.network
    nodes = sorted(net.nodes)
    pairs, tries = [], 0
    while sum(p[0] == "near" for p in pairs) < n_near and tries < n_near * 20:
        tries += 1
        c = net.cameras[rng.choice(cams)]
        th = rng.uniform(0, math.pi)
        dx, dy = 450 * math.cos(th), 450 * math.sin(th)
        a, b = net.nearest_node(c.x + dx, c.y + dy), net.nearest_node(c.x - dx, c.y - dy)
        na, nb = net.nodes[a], net.nodes[b]
        if a == b or math.hypot(na.x - c.x - dx, na.y - c.y - dy) > 100 \
                or math.hypot(nb.x - c.x + dx, nb.y - c.y + dy) > 100:
            continue
        pairs.append(("near", a, b))
    tries = 0
    while sum(p[0] == "random" for p in pairs) < n_rand and tries < n_rand * 50:
        tries += 1
        a, b = rng.sample(nodes, 2)
        na, nb = net.nodes[a], net.nodes[b]
        if 1000 <= math.hypot(na.x - nb.x, na.y - nb.y) <= 3000:
            pairs.append(("random", a, b))
    return pairs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", default=str(ROOT / "data" / "cities" / "bengaluru.json"))
    ap.add_argument("--layouts", type=int, default=7, help="random layouts in addition to the shipped one")
    ap.add_argument("--near", type=int, default=70)
    ap.add_argument("--random", type=int, default=25)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    city, known, dets = load(Path(args.city))
    net, rcfg = city.network, city.config.routing
    rng = random.Random(args.seed)
    all_cams = sorted(net.cameras)
    vids = sorted(known)
    t0 = time.time()

    # Video-level detector audit against ground truth (layout-independent).
    audit = []
    for c in vids:
        ds = [d for d in dets if d.camera_id == c]
        cr = [d for d in ds if d.is_crime]
        by = {}
        for d in cr:
            by[d.crime_type] = by.get(d.crime_type, 0) + 1
        audit.append({"camera": c, "true_class": known[c], "clips": len(ds),
                      "crime_clips": len(cr),
                      "crime_clip_share": (len(cr) / len(ds)) if ds else None,
                      "majority_crime_class": max(by, key=by.get) if by else None,
                      "crime_clips_by_conf": {str(t): sum(d.confidence >= t for d in cr)
                                              for t in THRESHOLDS}})
    (out / "video_audit.json").write_text(json.dumps(audit, indent=1))

    rows, cam_rows = [], []
    for li in range(args.layouts + 1):
        if li == 0:
            placement = {c: c for c in vids}
        else:
            pos = rng.sample(all_cams, len(vids))
            placement = dict(zip(vids, pos))
        perm_list = vids[:]
        while True:  # a derangement: every video's evidence lands elsewhere
            rng.shuffle(perm_list)
            if all(a != b for a, b in zip(vids, perm_list)):
                break
        perm = dict(zip(vids, perm_list))

        fields = {"O": field(city, relabel(dets, placement, "oracle", known))}
        for t in THRESHOLDS:
            fields[f"D@{t:.1f}"] = field(city, relabel(dets, placement, "det", known, thr=t))
        fields["SHUF"] = field(city, relabel(dets, placement, "det", known, thr=0.6, perm=perm))
        fO = fields["O"]

        for name, f in fields.items():
            for v in vids:
                cam = placement[v]
                cam_rows.append({"layout": li, "condition": name, "video_camera": v,
                                 "camera": cam, "true_class": known[v],
                                 "risk": round(f.camera_risks[cam].risk, 5)})

        pairs = sample_pairs(city, list(placement.values()), args.near, args.random, rng)
        for pi, (kind, a, b) in enumerate(pairs):
            S = shortest_path(net, a, b)
            if S is None:
                continue
            ES = exposure(fO, S)
            recs = {}
            try:
                for name, f in fields.items():
                    recs[name] = recommend(net, f, a, b, cfg=rcfg, strategy="detour_budget",
                                           max_detour_pct=30, now=city.reference_time)
            except ValueError:
                continue
            RO = recs["O"].route
            EO = exposure(fO, RO)
            cand = {k: v.route for k, v in recs.items()}
            cand["BLIND"] = S
            for name, R in cand.items():
                EX = exposure(fO, R)
                rec = recs.get(name)
                rows.append({
                    "layout": li, "pair": pi, "kind": kind, "condition": name,
                    "len_shortest": round(S.length_m, 2), "len_route": round(R.length_m, 2),
                    "is_shortest": R.signature == S.signature,
                    "oracle_is_shortest": RO.signature == S.signature,
                    "same_as_oracle": R.signature == RO.signature,
                    "true_exp_shortest": round(ES, 4), "true_exp_route": round(EX, 4),
                    "true_exp_oracle": round(EO, 4),
                    "claimed_reduction_pct": round(rec.comparison.exposure_reduction_pct, 4)
                    if rec is not None else 0.0,
                })
        print(f"layout {li}: {len(pairs)} pairs, {time.time() - t0:.0f}s elapsed", flush=True)

    with open(out / "per_pair.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "per_camera.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cam_rows[0]))
        w.writeheader()
        w.writerows(cam_rows)
    (out / "run_meta.json").write_text(json.dumps({
        "city": str(Path(args.city).name), "layouts": args.layouts + 1, "near": args.near,
        "random": args.random, "seed": args.seed, "thresholds": THRESHOLDS,
        "known_videos": len(vids), "excluded_withheld": 161 - len(vids),
        "detour_budget_pct": 30, "hotspot_threshold": HOT,
        "seconds": round(time.time() - t0, 1)}, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
