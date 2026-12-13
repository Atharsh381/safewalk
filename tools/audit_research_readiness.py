#!/usr/bin/env python
"""
Audit the project against the "fix before claiming anything" list
(gap analysis, Section 3). Read-only: it reports, it never edits.

Checks
  1. Time span of deployed detections vs. the decay half-life.
  2. Share of Normal rows; cameras with no footage; 'Withheld' videos.
  3. Whether the risk evaluation used simulated detections (circularity).
  4. Whether detector weights + split file needed to reproduce numbers exist.
  5. Random Forest class set vs. the deployed detector class set.

Usage
  python tools/audit_research_readiness.py \
      --city data/cities/bengaluru.json --outputs outputs
Exit code 1 if any BLOCKER is found, so it can gate a CI job.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pedsafe.config import RiskConfig  # noqa: E402
from pedsafe.taxonomy import UCF_CRIME_CLASSES  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--city", default=str(ROOT / "data/cities/bengaluru.json"))
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    args = ap.parse_args()
    out = Path(args.outputs)
    findings = []  # (level, message)

    def add(level, msg):
        findings.append((level, msg))

    # 1-2 ---------------------------------------------------------------
    city = json.loads(Path(args.city).read_text())
    dets = city.get("detections", [])
    ref = city.get("reference_time")
    if dets:
        ts = [d["timestamp"] for d in dets]
        span_days = (max(ts) - min(ts)) / 86400.0
        hl = RiskConfig().half_life_days
        lvl = "BLOCKER" if span_days < hl else "OK"
        add(lvl, f"Detections span {span_days:.2f} days vs half-life {hl} days"
                 + (" -> temporal decay / count discounting is effectively inactive."
                    if lvl == "BLOCKER" else "."))
        if ref:
            ages = [(ref - t) / 86400.0 for t in ts]
            add("INFO", f"Detection ages {min(ages):.2f}-{max(ages):.2f} days "
                        f"at reference_time.")
        n_norm = sum(1 for d in dets if d["crime_type"] == "Normal")
        add("INFO", f"{n_norm}/{len(dets)} rows ({n_norm / len(dets):.0%}) are Normal.")
        n_probs = sum(1 for d in dets if d.get("probs"))
        add("WARN" if n_probs == 0 else "OK",
            f"{n_probs}/{len(dets)} detections carry a probability vector "
            "(needed for the confusion-aware posterior; re-run inference).")
    dep = city.get("deployment") or {}
    assign = dep.get("assignments") or {}
    if assign:
        empty = sum(1 for v in assign.values() if not v)
        vids = [p for v in assign.values() for p in v]
        withheld = sum(1 for p in vids if "withheld" in p.lower())
        add("BLOCKER", f"Video->camera mapping is ASSIGNED, not measured "
                       f"(placement_mode={dep.get('placement_mode')}); the "
                       f"Bengaluru map is a demonstration only.")
        add("WARN", f"{empty}/{len(assign)} cameras have no footage.")
        if withheld:
            add("BLOCKER", f"{withheld} assigned videos come from a 'Withheld' "
                           "folder; identify their true labels/source first.")

    # 3 -----------------------------------------------------------------
    rpt = out / "evaluation" / "evaluation_report.txt"
    if rpt.exists():
        txt = rpt.read_text().lower()
        if "simulat" in txt:
            add("BLOCKER", "Risk evaluation report mentions simulated detections: "
                           "AUC/PAI are circular. Use geo/benchmark.py + "
                           "evaluation/uncertainty_eval.py on real incidents.")
    re_ = out / "evaluation" / "risk_eval.json"
    if re_.exists():
        add("INFO", f"risk_eval.json: {re_.read_text()[:300]}")

    # 4 -----------------------------------------------------------------
    m8 = out / "models" / "run_8class"
    has_w = any(m8.glob("*.pt")) if m8.exists() else False
    has_s = (m8 / "splits.json").exists() if m8.exists() else False
    if not (has_w and has_s):
        add("BLOCKER", "8-class result is not reproducible from the archive: "
                       f"weights present={has_w}, splits present={has_s}. "
                       "Retrain and regenerate before quoting macro-F1.")
    fr = out / "models" / "full_run" / "history.json"
    if fr.exists():
        try:
            h = json.loads(fr.read_text())
            best = (h.get("best") or {}).get("macro_f1")
            if best is not None:
                add("WARN" if best < 0.4 else "INFO",
                    f"Checkpoint shipped in full_run reached validation "
                    f"macro-F1 {best:.3f}.")
        except Exception as exc:  # noqa: BLE001
            add("INFO", f"could not parse full_run history: {exc}")
    dr = out / "evaluation" / "detection_results.json"
    if dr.exists():
        r = json.loads(dr.read_text())
        if "_provenance" in r:
            add("WARN", f"detection_results.json provenance: {r['_provenance'][:120]}...")
        pc = r.get("video_level", {}).get("per_class", {})
        if isinstance(pc, dict):
            nn = [v.get("support") for k, v in pc.items() if k == "Normal"]
        else:
            nn = [c["support"] for c in pc if c.get("class") == "Normal"]
        if nn and nn[0] < 30:
            add("WARN", f"False-alarm rate rests on {nn[0]} Normal test videos; "
                        "report a confidence interval or enlarge the Normal set.")
    if not (out / "evaluation" / "calibration.json").exists():
        add("WARN", "No calibration.json: run `python -m pedsafe.detection.evaluate "
                    "--calibrate --split val ...` (gap N1).")

    # 5 -----------------------------------------------------------------
    for rf in (out / "models" / "random_forest").glob("*_report.json"):
        txt = rf.read_text()
        extra = [c for c in ("Arson", "Assault", "Burglary", "Explosion", "Shooting",
                             "Vandalism") if c in txt and c not in UCF_CRIME_CLASSES]
        if extra:
            add("WARN", f"{rf.name} uses classes {extra} not in the deployed "
                        f"taxonomy {UCF_CRIME_CLASSES}; re-map before comparing.")

    order = {"BLOCKER": 0, "WARN": 1, "INFO": 2, "OK": 3}
    for lvl, msg in sorted(findings, key=lambda t: order[t[0]]):
        print(f"[{lvl:7s}] {msg}")
    return 1 if any(l == "BLOCKER" for l, _ in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
