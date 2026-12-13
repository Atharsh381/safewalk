"""
Anomaly gate: let a weakly-supervised video anomaly detector decide WHETHER a
clip is a crime, and keep R3D-18 for WHICH crime it is.

Why (see RESEARCH_2026.md): the shipped Bengaluru map has hotspots created by
classifier false alarms (a Normal video scored 0.84) and holes created by
misses (a Robbery video scored 0). 2026 weakly-supervised VAD models such as
DeSC (arXiv:2603.19780, code: github.com/imzht/DeSC) are trained for exactly
the crime-vs-normal question, with temporal localisation. This module is the
small seam that lets their per-snippet scores feed PedSafe. It does NOT
contain DeSC: run DeSC with its own code and export its scores to the CSV
format below.

Input CSV (PedSafe's own format -- not DeSC's native output):

    video,start_frame,end_frame,score
    Robbery093_x264,0,15,0.03
    Robbery093_x264,16,31,0.91
    ...

`video` is the file stem. `score` in [0, 1]. Each detection's clip window is
[start_frame, start_frame + clip_frames); its anomaly score is the MAX score
of the snippets that overlap that window (max, because one anomalous snippet
inside a window makes the window anomalous).

Usage:

    python -m pedsafe.detection.anomaly_gate \\
        --detections outputs/detections.json \\
        --scores outputs/desc_scores.csv \\
        --out outputs/detections_gated.json \\
        --clip-frames 64 --threshold 0.5

Detections must carry their probability vector (`probs`), which means
re-running `pedsafe.detection.infer` -- the shipped bundle has none (see the
audit script). Rows without probs, or without a matching score, pass through
unchanged and are counted in the summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..risk.scoring import Detection
from .infer import detection_from_probs

Snippets = Dict[str, List[Tuple[int, int, float]]]


def load_anomaly_scores(path: str | Path) -> Snippets:
    """CSV -> {video_stem: [(start_frame, end_frame, score), ...]} sorted."""
    out: Snippets = defaultdict(list)
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        need = {"video", "start_frame", "end_frame", "score"}
        missing = need - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            s = float(row["score"])
            if not 0.0 <= s <= 1.0:
                raise ValueError(f"{path}: score {s} outside [0, 1]")
            out[Path(row["video"]).stem].append(
                (int(row["start_frame"]), int(row["end_frame"]), s))
    for v in out.values():
        v.sort()
    return dict(out)


def window_score(snippets: Sequence[Tuple[int, int, float]], start: int,
                 clip_frames: int) -> Optional[float]:
    """Max score over snippets overlapping [start, start + clip_frames)."""
    end = start + clip_frames - 1
    hits = [s for a, b, s in snippets if a <= end and b >= start]
    return max(hits) if hits else None


_CLIP_RE = re.compile(r"^(?P<stem>.+)_(?P<start>\d+)$")


def _clip_key(det: Detection) -> Optional[Tuple[str, int]]:
    """(video stem, start frame) from clip_id '<stem>_<start:07d>' (infer.py)."""
    if not det.clip_id:
        return None
    m = _CLIP_RE.match(det.clip_id)
    if not m:
        return None
    stem = Path(det.video).stem if det.video else m.group("stem")
    return stem, int(m.group("start"))


def regate(detections: Sequence[Detection], scores: Snippets, clip_frames: int,
           threshold: float = 0.5) -> Tuple[List[Detection], Dict[str, int]]:
    """Apply the gate to every detection that has probs and a matching score."""
    out: List[Detection] = []
    stats = {"gated": 0, "no_probs": 0, "no_score": 0,
             "crime_before": 0, "crime_after": 0}
    for d in detections:
        stats["crime_before"] += int(d.is_crime)
        key = _clip_key(d)
        if not d.probs:
            stats["no_probs"] += 1
            out.append(d)
        elif key is None or key[0] not in scores:
            stats["no_score"] += 1
            out.append(d)
        else:
            a = window_score(scores[key[0]], key[1], clip_frames)
            if a is None:
                stats["no_score"] += 1
                out.append(d)
            else:
                stats["gated"] += 1
                out.append(detection_from_probs(
                    d.camera_id, d.timestamp, d.probs, threshold=1.0,
                    clip_id=d.clip_id, video=d.video, count=d.count,
                    anomaly_score=a, anomaly_threshold=threshold))
        stats["crime_after"] += int(out[-1].is_crime)
    return out, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-frames", type=int, required=True,
                    help="frames covered by one detection window in infer.py")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="anomaly score needed to call a clip a crime; tune on validation")
    args = ap.parse_args(argv)

    raw = json.loads(Path(args.detections).read_text())
    rows = raw["detections"] if isinstance(raw, dict) else raw
    dets = [Detection.from_dict(r) for r in rows]
    gated, stats = regate(dets, load_anomaly_scores(args.scores),
                          args.clip_frames, args.threshold)
    payload = [d.to_dict() for d in gated]
    if isinstance(raw, dict):
        raw = {**raw, "detections": payload, "anomaly_gate": {
            "scores": str(args.scores), "threshold": args.threshold,
            "clip_frames": args.clip_frames, **stats}}
    else:
        raw = payload
    Path(args.out).write_text(json.dumps(raw, indent=1))
    print(json.dumps(stats, indent=1))
    if stats["gated"] == 0:
        print("No detection was gated: check that detections carry `probs` "
              "and that video stems in the CSV match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
