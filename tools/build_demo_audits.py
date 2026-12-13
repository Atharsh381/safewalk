"""Build the demo street-audit layer from a REAL perceived-safety dataset.

Source: Streetception (Milias et al., AGILE GIScience 2023, doi:10.5194/agile-giss-4-8-2023; data
doi:10.5281/zenodo.7712811; MIT licence). 403 participants rated 753 street locations in Frankfurt for
perceived safety (1-5) and wrote why. We code the written reasons into the safety-audit factors PedSafe uses
(content analysis with a fixed keyword codebook, negations first):

    light  (lamps / lit / bright  vs  dark / shadows / no light)
    walk   (wide pavement / sidewalk  vs  narrow / no pavement)
    people (people / busy / shops  vs  empty / deserted / lonely)
    open   (open / overlooked / visible  vs  hidden / bushes / enclosed)
    traffic(calm / crossings  vs  traffic / cars / fast)

factor value = (pos + 0.5) / (pos + neg + 1)   (Laplace / Jeffreys smoothing toward neutral)
safety       = (safety_avg - 1) / 4            (the participants' own rating, 0..1)

These are real ratings of real streets, but in PedSafe they are ASSIGNED to streets near the selected place for
demonstration (labelled "DEMO DATA: simulated audit points"). They are not audits of those streets.
"""
import csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "streetception_data_per_location.csv"
OUT = ROOT / "app_live" / "static" / "demo_audits.json"

CODEBOOK = {   # (negative phrases, positive phrases); negatives are matched and removed first
    "light": ([r"\bno (street ?)?light", r"not (a lot of|much|enough) light", r"lack of light", r"\bnot (well )?lit\b", r"poor(ly)? lit",
               r"\bdark", r"shadow", r"\bdim\b", r"badly lit", r"few (street ?)?lights"],
              [r"street ?lamp", r"\blamps?\b", r"street ?lights?", r"\blights?\b", r"well lit", r"\blit\b", r"bright", r"lighting"]),
    "walk": ([r"no (pave|side)", r"narrow (pave|side|foot|walk)", r"small (pave|side)", r"uneven", r"no foot", r"\bnarrow\b"],
             [r"pavement", r"sidewalk", r"footpath", r"walkway", r"pedestrian", r"wide (street|pave|side|walk)", r"\bwide\b"]),
    "people": ([r"no (one|body|people)", r"nobody", r"\bempty", r"desert", r"lonely", r"isolat", r"abandon", r"no shops"],
               [r"\bpeople", r"\bbusy\b(?! (road|street))", r"lively", r"\bshops?\b", r"\bcaf", r"restaurant", r"crowd", r"neighbo", r"residential"]),
    "open": ([r"no visib", r"not visible", r"hidden", r"hiding", r"bush", r"enclosed", r"\bcorner", r"alley", r"underpass", r"tunnel", r"overgrown", r"blind"],
             [r"\bopen\b", r"overlook", r"visib", r"spacious", r"clear view", r"see far", r"wide view"]),
    "traffic": ([r"fast (car|traffic)", r"heavy traffic", r"busy road", r"lots of (car|traffic)", r"\btraffic\b", r"\bcars?\b(?! (are|is|look))", r"speed"],
                [r"no traffic", r"low traffic", r"little traffic", r"calm", r"crossing", r"zebra", r"traffic light", r"car.?free"]),
}
# phrases that are positive for traffic but contain the word traffic/cars: match these before negatives
TRAFFIC_POS_FIRST = [r"no traffic", r"low traffic", r"little traffic", r"traffic light", r"car.?free", r"no cars?"]


def code(text: str) -> dict:
    counts = {k: [0, 0] for k in CODEBOOK}
    for reason in (text or "").lower().split("|"):
        for k, (neg, pos) in CODEBOOK.items():
            t = reason
            if k == "traffic":
                for p in TRAFFIC_POS_FIRST:
                    if re.search(p, t):
                        counts[k][0] += 1; t = re.sub(p, " ", t)
            n = sum(1 for p in neg if re.search(p, t))
            for p in neg:
                t = re.sub(p, " ", t)
            q = sum(1 for p in pos if re.search(p, t))
            counts[k][1] += min(n, 1); counts[k][0] += min(q, 1)   # one vote per rater per factor
    return {k: (None if p + n == 0 else round((p + 0.5) / (p + n + 1), 3)) for k, (p, n) in counts.items()}


def main() -> None:
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    out = []
    for r in rows:
        try:
            avg, cnt = float(r["safety_avg"]), int(r["rating_count"])
        except (TypeError, ValueError):
            continue
        if cnt < 3:
            continue
        f = code(r["safety_reason"] if r["safety_reason"] != "NULL" else "")
        safety = round((avg - 1) / 4, 3)
        reasons = [x.strip() for x in (r["safety_reason"] or "").split("|") if x.strip() and x != "NULL"][:3]
        reasons = [x[:70] for x in reasons]
        lvl = "poor" if safety < 0.45 or (f["light"] is not None and f["light"] <= 0.3) else "good" if safety >= 0.7 else "fair"
        out.append({"id": "A" + r["image_point_id"], "safety": safety, "raters": cnt, "f": f, "level": lvl, "reasons": reasons})
    out.sort(key=lambda a: a["safety"])
    meta = {"label": "DEMO DATA: simulated audit points",
            "source": "Streetception perceived-safety ratings (Milias et al., AGILE 2023; zenodo 7712811; MIT licence)",
            "note": "Real ratings of real streets in Frankfurt, ASSIGNED to streets near the selected place for demonstration.",
            "n_locations": len(out), "n_raters": 403,
            "coding": "keyword codebook on participants' reasons; factor = (pos+0.5)/(pos+neg+1)",
            "levels": {k: sum(a["level"] == k for a in out) for k in ("poor", "fair", "good")},
            "coverage": {k: sum(a["f"][k] is not None for a in out) for k in CODEBOOK}}
    OUT.write_text(json.dumps({"meta": meta, "audits": out}, separators=(",", ":"), ensure_ascii=False))
    print(json.dumps(meta, indent=1)); print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
