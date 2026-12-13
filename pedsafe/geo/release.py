"""
Release package for the geo-grounded semi-synthetic benchmark (NOVELTY.md, C5).

Writes, into one directory:
    benchmark.json      Benchmark.save() output (carries the SIMULATED COUPLING banner)
    cameras.csv         camera id, node, x/y metres, lat/lng
    detections.csv      camera, timestamp, CLIP ID, predicted class, confidence,
                        full probability vector (JSON) -- NO VIDEO
    incidents_fit.csv / incidents_test.csv   the real incident records used
    manifest.json       SHA-256 of every file, generation parameters, software
                        and Python versions, the banner
    DATASHEET.md        pre-filled from the metadata; fields only the authors
                        can answer are marked TODO

UCF-Crime is distributed by its authors for research use; check its terms
before redistributing anything derived from it. This package ships clip IDS
and model outputs only, so a user must obtain the videos from the original
source to reproduce the probability vectors. Incident data keep their
publisher's licence; record it in the datasheet.

The datasheet layout follows the questions of "Datasheets for Datasets"
(Gebru et al.; VERIFY the citation and venue before citing).
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from .benchmark import SIMULATED_COUPLING_BANNER, Benchmark


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_incidents(path: Path, incidents) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["incident_id", "lat", "lng", "timestamp_unix", "category",
                    "mapped_class", "source", "count"])
        for i in incidents:
            w.writerow([i.incident_id, i.lat, i.lng, i.timestamp, i.category,
                        i.mapped_class, i.source, i.count])


DATASHEET_TEMPLATE = """# Datasheet: PedSafe geo-grounded semi-synthetic benchmark

> {banner}

## Motivation
- Purpose: stress-test pipelines that turn surveillance-video classifier output
  into street-level risk maps and pedestrian routes, against REAL later incidents.
- Created by / funded by: TODO (authors).

## Composition
- Cameras: {n_cameras} virtual cameras at real street intersections
  (camera_fraction = {camera_fraction}, seed = {seed}).
- Evidence: one clip per camera per {window_hours} h window, {n_detections} detections in total.
  Clip probability vectors come from a classifier run on HELD-OUT test clips
  (clip bank split: `{clip_bank_split}`).
- Incidents: {n_fit} fit-period and {n_test} test-period records, source: {sources}.
- Time split: evidence from [{t_start}, {t_split}), scoring on [{t_split}, {t_end}).
- Coupling: a clip of class k is drawn when a real incident of class k occurred
  within {radius_m} m of a camera in that window; otherwise a Normal clip.
  Windows whose incident class had no held-out clip: {missing}.
- Controls used to build this instance: shuffle_evidence = {shuffle},
  degrade_temperature = {degrade}, label_noise = {label_noise}.
- Does it contain video? NO. Clip IDs and model outputs only.
- Personal data: incident records as published by their source. TODO: confirm
  the publisher's anonymisation (e.g. block-level locations) and licence.

## Collection process
- Incidents: TODO (portal, download date, query, licence).
- Classifier: TODO (architecture, checkpoint hash, training split file).

## Uses
- Intended: relative comparison of evidence-handling, uncertainty and routing
  methods under identical inputs.
- NOT intended: claims about real-world safety, about any city's actual risk,
  or about the effect of cameras on crime. No clip was recorded at these places.

## Distribution and maintenance
- Licence of this package: TODO. Licence of the incident data: TODO.
- UCF-Crime: obtain from its authors; check its terms before any redistribution.
- Maintainer / contact: TODO.

Generated {generated} by pedsafe {version}.
"""


def export_release(bm: Benchmark, out_dir: str | Path, network=None,
                   extra_meta: Optional[Dict] = None) -> Dict[str, str]:
    from .. import __version__

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bm.save(out / "benchmark.json")
    with (out / "cameras.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["camera_id", "node_id", "x_m", "y_m", "lat", "lng"])
        for c in bm.cameras:
            w.writerow([c.id, c.node_id, c.x, c.y, c.lat, c.lng])
    with (out / "detections.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["camera_id", "timestamp_unix", "clip_id", "predicted_class",
                    "confidence", "probs_json"])
        for d in bm.detections:
            w.writerow([d.camera_id, d.timestamp, d.clip_id, d.crime_type,
                        d.confidence, json.dumps(d.probs or {})])
    _write_incidents(out / "incidents_fit.csv", bm.fit_incidents)
    _write_incidents(out / "incidents_test.csv", bm.test_incidents)
    if network is not None:
        network.save(out / "network.json")

    m = bm.meta

    def iso(t):
        return datetime.fromtimestamp(t, timezone.utc).isoformat() if t is not None else "?"

    sources = sorted({i.source for i in list(bm.fit_incidents) + list(bm.test_incidents)})
    (out / "DATASHEET.md").write_text(DATASHEET_TEMPLATE.format(
        banner=SIMULATED_COUPLING_BANNER, n_cameras=m.get("n_cameras"),
        camera_fraction=m.get("camera_fraction"), seed=m.get("seed"),
        window_hours=m.get("window_hours"), n_detections=len(bm.detections),
        clip_bank_split=m.get("clip_bank_split"), n_fit=len(bm.fit_incidents),
        n_test=len(bm.test_incidents), sources=", ".join(sources) or "?",
        t_start=iso(m.get("t_start")), t_split=iso(m.get("t_split")),
        t_end=iso(m.get("t_end")), radius_m=m.get("radius_m"),
        missing=m.get("windows_without_matching_clip_class"),
        shuffle=m.get("shuffle_evidence"), degrade=m.get("degrade_temperature"),
        label_noise=m.get("label_noise"),
        generated=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        version=__version__), encoding="utf-8")

    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = {
        "BANNER": SIMULATED_COUPLING_BANNER,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pedsafe_version": __version__, "python": platform.python_version(),
        "benchmark_meta": m, "extra": extra_meta or {},
        "files": {p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size} for p in files},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return {p.name: str(p) for p in sorted(out.iterdir())}
