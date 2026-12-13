#!/usr/bin/env python3
"""
Build the DEMO incident layer for PedSafe Live from the project's own research dataset.

    python tools/build_demo_incidents.py      -> app_live/static/demo_incidents.json

Source: data/cities/bengaluru.json -> 18,125 clip-level outputs of the project's 3D-CNN on UCF-Crime test
videos, each ASSIGNED to one of 921 real Bengaluru camera positions (data/bengaluru_cameras.csv, from
OpenStreetMap). UCF-Crime footage is from elsewhere, so these are SIMULATED incidents for demonstration:
the app labels them as such everywhere they appear.

An "incident" = a run of consecutive clips of the same crime class from the same video at the same camera
(gap <= 2 clips), so one long video does not count as hundreds of incidents. Each incident carries the
class severity from pedsafe/taxonomy.py and the model's mean confidence.
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pedsafe.taxonomy import severity_of  # noqa: E402

OUT = ROOT / "app_live" / "static" / "demo_incidents.json"
MIN_CONF = 0.6


def clip_index(clip_id: str) -> int:
    m = re.search(r"_(\d+)$", clip_id or "")
    return int(m.group(1)) if m else 0


def main() -> None:
    city = json.loads((ROOT / "data" / "cities" / "bengaluru.json").read_text())
    cams = {r["id"]: (float(r["lat"]), float(r["lng"]), r["name"]) for r in csv.DictReader(open(ROOT / "data" / "bengaluru_cameras.csv"))}
    dets = [d for d in city["detections"] if d["crime_type"] != "Normal" and d["confidence"] >= MIN_CONF and d["camera_id"] in cams]
    groups = defaultdict(list)                                  # (camera, video, class) -> detections
    for d in dets:
        groups[(d["camera_id"], d.get("video", ""), d["crime_type"])].append(d)
    sites = defaultdict(lambda: {"incidents": []})
    for (cam, video, cls), ds in groups.items():
        ds.sort(key=lambda d: clip_index(d["clip_id"]))
        run = [ds[0]]
        for d in ds[1:] + [None]:
            # clip ids step by the clip stride (32 frames here): consecutive => same incident
            if d is not None and clip_index(d["clip_id"]) - clip_index(run[-1]["clip_id"]) <= 3 * 32:
                run.append(d); continue
            sites[cam]["incidents"].append({
                "type": cls, "severity": severity_of(cls), "confidence": round(sum(x["confidence"] for x in run) / len(run), 3),
                "clips": len(run), "video": Path(video).stem, "time": round(run[0]["timestamp"])})
            if d is not None:
                run = [d]
    out = []
    for cam, s in sites.items():
        lat, lng, name = cams[cam]
        inc = sorted(s["incidents"], key=lambda i: -i["severity"] * i["confidence"])
        by = defaultdict(int)
        for i in inc:
            by[i["type"]] += 1
        risk = sum(i["severity"] * i["confidence"] for i in inc)          # expected severity-weighted incidents
        out.append({"id": cam, "lat": lat, "lng": lng, "name": name, "n": len(inc), "risk": round(risk, 3),
                    "types": dict(sorted(by.items(), key=lambda kv: -kv[1])), "incidents": inc[:12]})
    # Empirical Bayes (Highway Safety Manual method, Hauer et al.): a site's expected incident count is a
    # weighted blend of its observed count and the mean of similar sites, which corrects regression-to-the-mean
    # (a site with 1-2 detections is not as safe/unsafe as it looks; a site with 40 is trusted more).
    #   mu = mean count, phi = NB dispersion from moments: var = mu + mu^2/phi
    #   w  = 1 / (1 + mu/phi),  n_EB = w*mu + (1-w)*n,  risk_EB = n_EB * (risk / n)
    ns = [s["n"] for s in out]
    mu = sum(ns) / len(ns); var = sum((x - mu) ** 2 for x in ns) / (len(ns) - 1)
    phi = mu * mu / (var - mu) if var > mu else 1e9
    w = 1.0 / (1.0 + mu / phi)
    for s in out:
        n_eb = w * mu + (1 - w) * s["n"]
        s["risk_raw"] = s["risk"]; s["n_eb"] = round(n_eb, 2)
        s["risk"] = round(n_eb * s["risk_raw"] / s["n"], 3)
    out.sort(key=lambda s: -s["risk"])
    mx = max(s["risk"] for s in out)
    for s in out:
        s["level"] = "high" if s["risk"] >= 0.35 * mx or s["n"] >= 8 else "medium" if s["risk"] >= 0.08 * mx or s["n"] >= 3 else "low"
    meta = {"label": "DEMO DATA: simulated incidents",
            "note": "Model detections on UCF-Crime test videos (not Bengaluru footage), assigned to real Bengaluru "
                    "camera positions for demonstration. Not real incidents.",
            "source": "PedSafe research dataset (data/cities/bengaluru.json), 3D-CNN R3D-18, confidence >= 0.6",
            "n_detections": len(dets), "n_incidents": sum(s["n"] for s in out), "n_sites": len(out),
            "n_cameras": len(cams), "area": city["deployment"].get("area_label", ""), "sigma_m": 120,
            "empirical_bayes": {"mu": round(mu, 3), "phi": round(phi, 3), "w": round(w, 3),
                                "method": "HSM Empirical Bayes: n_EB = w*mu + (1-w)*n, w = 1/(1+mu/phi)"}}
    OUT.write_text(json.dumps({"meta": meta, "sites": out}, separators=(",", ":")))
    print(f"{meta['n_detections']} detections -> {meta['n_incidents']} incidents at {meta['n_sites']} sites "
          f"({sum(s['level'] == 'high' for s in out)} high) -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
