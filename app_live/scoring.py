"""
Route safety scoring from REAL, inspectable map data.

There is no public, geocoded crime-incident dataset for Bengaluru, so this module does NOT claim to
predict crime. It scores the walking environment along a route using the factors of the Safetipin
safety audit (widely used by Indian cities), each measured from OpenStreetMap features:

  factor        OSM evidence                                                   unknown when...
  ----------    ------------------------------------------------------------   ------------------------
  Lighting      street lamps within 30 m, lit=yes/no on the way                no lamp and no lit tag
  Walk path     sidewalk=*, footway/pedestrian ways, road class                untagged major road
  People        shops / eateries / banks within 50 m (open now at night)       never: 0 POIs is a fact
  Transport     bus stop or metro/rail entrance within 150 m                   never
  Security      police station within 600 m                                    never
  Feeling       community reports within 40 m (unverified, shown as such)      never

Unknown values count as neutral (0.5) and lower the route's DATA COVERAGE, which the app displays,
so a poorly mapped street is never presented as a safe one.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

from .geo import GridIndex, Proj, haversine, sample_path, seg_dist

COMMERCIAL_AMENITY = {"restaurant", "cafe", "fast_food", "bank", "atm", "pharmacy", "fuel", "marketplace",
                      "bus_station", "clinic", "hospital"}
MAJOR = {"trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"}
QUIET = {"residential", "living_street", "unclassified"}
ISOLATED = {"service", "track", "path", "steps", "bridleway", "cycleway"}
PED = {"footway", "pedestrian", "corridor"}

REPORT_WEIGHT = {"harassment": 0.35, "theft": 0.3, "isolated": 0.2, "lighting": 0.2, "dogs": 0.15,
                 "footpath": 0.1, "traffic": 0.15, "other": 0.1}

WEIGHTS_DAY = {"light": 0.05, "walk": 0.35, "people": 0.30, "transit": 0.15, "security": 0.15}
WEIGHTS_NIGHT = {"light": 0.35, "walk": 0.20, "people": 0.30, "transit": 0.05, "security": 0.10}


def is_night(hour: int) -> bool:
    return hour >= 19 or hour < 6


# ------------------------------------------------------------------------- opening_hours (common subset)
_DAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]


def open_at(oh: str, when: datetime) -> Optional[bool]:
    """Evaluate simple OSM opening_hours ('24/7', 'Mo-Sa 09:00-21:00; Su 10:00-14:00', '10:00-22:00').
    Returns None when the string is missing or too complex to evaluate honestly."""
    if not oh:
        return None
    s = oh.strip()
    if s == "24/7":
        return True
    day = _DAYS[when.weekday()]
    minute = when.hour * 60 + when.minute
    result: Optional[bool] = None
    parsed = 0
    for rule in s.split(";"):
        rule = rule.strip()
        if not rule:
            continue
        m = re.fullmatch(r"((?:[A-Z][a-z](?:-[A-Z][a-z])?,?)+)?\s*((?:\d{1,2}:\d{2}-\d{1,2}:\d{2}\+?,?\s*)+|off|closed)", rule)
        if not m:
            return None
        days, times = m.group(1), m.group(2)
        parsed += 1
        applies = True
        if days:
            applies = False
            for part in days.strip(",").split(","):
                if "-" in part:
                    a, b = part.split("-")
                    if a not in _DAYS or b not in _DAYS:
                        return None
                    ia, ib = _DAYS.index(a), _DAYS.index(b)
                    rng = range(ia, ib + 1) if ia <= ib else list(range(ia, 7)) + list(range(0, ib + 1))
                    applies |= _DAYS.index(day) in rng
                elif part in _DAYS:
                    applies |= part == day
                else:
                    return None
        if not applies:
            continue
        if times in ("off", "closed"):
            result = False
            continue
        result = False
        for span in re.findall(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", times):
            a = int(span[0]) * 60 + int(span[1]); b = int(span[2]) * 60 + int(span[3])
            if b <= a:
                b += 24 * 60
            if a <= minute < b or a <= minute + 24 * 60 < b:
                result = True
    if result is None and parsed:
        return False          # rules parsed, none covers today -> closed
    return result


# ------------------------------------------------------------------------- index of OSM features
class Features:
    def __init__(self, overpass: dict, proj: Proj):
        self.proj = proj
        self.ways = GridIndex(40)
        self.lamps = GridIndex(40)
        self.pois = GridIndex(60)
        self.transit = GridIndex(100)
        self.police: List[Tuple[float, float, dict]] = []
        self.counts = {"lamps": 0, "ways": 0, "ways_lit_tag": 0, "ways_sidewalk_tag": 0, "pois": 0,
                       "transit": 0, "police": 0}
        seen = set()
        for e in overpass.get("elements", []):
            k = (e.get("type"), e.get("id"))
            if k in seen:
                continue
            seen.add(k)
            t = e.get("tags", {}) or {}
            if e.get("type") == "node":
                x, y = proj.xy((e["lat"], e["lon"]))
                if t.get("highway") == "street_lamp":
                    self.lamps.add_point(x, y, t); self.counts["lamps"] += 1
                elif t.get("highway") == "bus_stop" or t.get("railway") in ("station", "subway_entrance") \
                        or t.get("public_transport") == "station" or t.get("amenity") == "bus_station":
                    self.transit.add_point(x, y, t); self.counts["transit"] += 1
                if t.get("amenity") == "police":
                    self.police.append((x, y, t)); self.counts["police"] += 1
                if "shop" in t or t.get("amenity") in COMMERCIAL_AMENITY:
                    self.pois.add_point(x, y, t); self.counts["pois"] += 1
            elif e.get("type") == "way" and e.get("geometry"):
                g = [proj.xy((p["lat"], p["lon"])) for p in e["geometry"]]
                if "highway" in t:
                    self.counts["ways"] += 1
                    self.counts["ways_lit_tag"] += "lit" in t
                    self.counts["ways_sidewalk_tag"] += any(k.startswith("sidewalk") for k in t) or t.get("highway") in PED
                    for i in range(len(g) - 1):
                        self.ways.add_segment(*g[i], *g[i + 1], t)
                elif t.get("amenity") == "police":
                    cx = sum(p[0] for p in g) / len(g); cy = sum(p[1] for p in g) / len(g)
                    self.police.append((cx, cy, t)); self.counts["police"] += 1

    def nearest_way(self, x: float, y: float, r: float = 25.0) -> Optional[dict]:
        best, bt = r, None
        for s in self.ways.near(x, y, r):
            d = seg_dist(x, y, s[0], s[1], s[2], s[3])
            if d < best:
                best, bt = d, s[4]
        return bt

    def count_points(self, idx: GridIndex, x: float, y: float, r: float, pred=None) -> int:
        n = 0
        for p in idx.near(x, y, r):
            if (p[0] - x) ** 2 + (p[1] - y) ** 2 <= r * r and (pred is None or pred(p[2])):
                n += 1
        return n


# ------------------------------------------------------------------------- per-sample factors
def sample_factors(F: Features, x: float, y: float, when: datetime, reports_xy: list) -> dict:
    night = is_night(when.hour)
    way = F.nearest_way(x, y) or {}
    hw = way.get("highway", "")
    f: Dict[str, Optional[float]] = {}
    src: Dict[str, str] = {}

    # Lighting
    lamps = F.count_points(F.lamps, x, y, 30)
    lit = way.get("lit")
    if lamps:
        f["light"], src["light"] = 1.0, f"{lamps} street lamp(s) mapped within 30 m"
    elif lit in ("yes", "24/7", "automatic", "limited"):
        f["light"], src["light"] = (1.0 if lit != "limited" else 0.6), f"street tagged lit={lit}"
    elif lit == "no":
        f["light"], src["light"] = 0.0, "street tagged lit=no (unlit)"
    else:
        f["light"], src["light"] = None, "no lighting data"

    # Walk path
    sw = way.get("sidewalk") or way.get("sidewalk:both") or ""
    if hw in PED:
        f["walk"], src["walk"] = 1.0, f"pedestrian way ({hw})"
    elif sw in ("both", "left", "right", "yes", "separate"):
        f["walk"], src["walk"] = 1.0, f"footpath mapped (sidewalk={sw})"
    elif sw in ("no", "none"):
        f["walk"], src["walk"] = 0.25, "no footpath (sidewalk=no)"
    elif hw in QUIET:
        f["walk"], src["walk"] = 0.7, f"quiet {hw} street"
    elif hw in ISOLATED:
        f["walk"], src["walk"] = 0.4, f"{hw} (often unpaved / secluded)"
    else:
        f["walk"], src["walk"] = None, (f"{hw} road, footpath not mapped" if hw else "no street data")

    # People / eyes on the street
    if night:
        open_n = F.count_points(F.pois, x, y, 50, lambda t: open_at(t.get("opening_hours", ""), when) is True)
        unknown_n = F.count_points(F.pois, x, y, 50, lambda t: open_at(t.get("opening_hours", ""), when) is None)
        score = min(1.0, (open_n + 0.35 * unknown_n) / 4.0)
        if hw in MAJOR:
            score = max(score, 0.35)
        f["people"], src["people"] = score, f"{open_n} open + {unknown_n} unknown-hours places within 50 m"
    else:
        n = F.count_points(F.pois, x, y, 50)
        score = min(1.0, n / 4.0)
        if hw in MAJOR:
            score = max(score, 0.5)
        f["people"], src["people"] = score, f"{n} shops/eateries within 50 m"

    f["transit"] = 1.0 if F.count_points(F.transit, x, y, 150) else 0.0
    f["security"] = 1.0 if any((p[0] - x) ** 2 + (p[1] - y) ** 2 < 600 ** 2 for p in F.police) else 0.0

    # Community reports (unverified)
    pen = 0.0
    hits = []
    for rx, ry, rep in reports_xy:
        if (rx - x) ** 2 + (ry - y) ** 2 <= 40 ** 2:
            w = REPORT_WEIGHT.get(rep["category"], 0.1) * min(1.0, 0.5 + 0.25 * rep.get("confirms", 1))
            pen += w
            hits.append(rep["id"])
    return {"f": f, "src": src, "report_penalty": min(0.5, pen), "report_ids": hits, "hw": hw, "night": night}


def score_sample(s: dict) -> float:
    W = WEIGHTS_NIGHT if s["night"] else WEIGHTS_DAY
    tot = sum(W[k] * (s["f"][k] if s["f"][k] is not None else 0.5) for k in W)
    return max(0.0, min(1.0, tot - s["report_penalty"]))


# ------------------------------------------------------------------------- route scoring
def score_route(coords: Sequence[Tuple[float, float]], F: Features, when: datetime, reports: list,
                step: float = 20.0) -> dict:
    pr = F.proj
    reps = [(*pr.xy((r["lat"], r["lng"])), r) for r in reports]
    samples = sample_path(coords, step)
    rows = []
    for p, d, w in samples:
        x, y = pr.xy(p)
        s = sample_factors(F, x, y, when, reps)
        s["score"] = score_sample(s)
        s["d"], s["w"], s["p"] = d, w, p
        rows.append(s)
    L = sum(r["w"] for r in rows) or 1.0
    avg = lambda key: sum(r["w"] * (r["f"][key] if r["f"][key] is not None else 0) for r in rows) / L
    known = lambda key: sum(r["w"] for r in rows if r["f"][key] is not None) / L
    score = sum(r["w"] * r["score"] for r in rows) / L
    night = is_night(when.hour)

    # stretches: dark (light==0, or unknown light on a minor road at night) and isolated (no people at night)
    def runs(pred, min_len):
        out, start, length = [], None, 0.0
        for r in rows + [None]:
            if r is not None and pred(r):
                if start is None:
                    start, length = r, 0.0
                length += r["w"]
                last = r
            elif start is not None:
                if length >= min_len:
                    out.append({"from_m": round(start["d"]), "to_m": round(last["d"]), "length_m": round(length),
                                "lat": start["p"][0], "lng": start["p"][1]})
                start = None
        return out

    dark = runs(lambda r: r["f"]["light"] == 0.0 or (night and r["f"]["light"] is None and r["hw"] not in MAJOR
                                                      and r["f"]["people"] < 0.25), 80) if night else []
    isolated = runs(lambda r: r["f"]["people"] < 0.15 and r["hw"] not in MAJOR, 150) if night else []
    report_ids = sorted({i for r in rows for i in r["report_ids"]})

    # coloured pieces for the map: consecutive samples with the same band
    def band(r):
        return "good" if r["score"] >= 0.62 else "ok" if r["score"] >= 0.45 else "poor"
    pieces, cur = [], None
    for r in rows:
        b = band(r)
        if cur and cur["band"] == b:
            cur["coords"].append(r["p"])
        else:
            if cur:
                cur["coords"].append(r["p"])
            cur = {"band": b, "coords": [r["p"]]}
            pieces.append(cur)

    return {
        "score": round(100 * score),
        "factors": {k: round(100 * avg(k)) for k in ("light", "walk", "people", "transit", "security")},
        "coverage": {k: round(100 * known(k)) for k in ("light", "walk")},
        "dark_stretches": dark, "isolated_stretches": isolated, "reports_on_route": report_ids,
        "lit_share": round(100 * sum(r["w"] for r in rows if r["f"]["light"] == 1.0) / L),
        "footpath_share": round(100 * sum(r["w"] for r in rows if (r["f"]["walk"] or 0) >= 1.0) / L),
        "busy_share": round(100 * sum(r["w"] for r in rows if r["f"]["people"] >= 0.5) / L),
        "pieces": [{"band": p["band"], "coords": [[round(a, 6), round(b, 6)] for a, b in p["coords"]]} for p in pieces],
        "night": night,
        "samples": [{"d": round(r["d"]), "score": round(100 * r["score"]), "light": r["f"]["light"],
                     "why": r["src"].get("light", "")} for r in rows[:: max(1, len(rows) // 400)]],
    }


def explain(best: dict, fastest: dict) -> List[str]:
    """Plain-language reasons, only from measured numbers."""
    out = []
    if best is fastest:
        return ["The shortest route is also the best-scoring one we found."]
    db, df = best["safety"], fastest["safety"]
    if db["lit_share"] > df["lit_share"] + 5:
        out.append(f"{db['lit_share']}% of it runs past mapped street lighting vs {df['lit_share']}% on the shortest route.")
    if db["busy_share"] > df["busy_share"] + 5:
        out.append(f"{db['busy_share']}% passes shops or busy roads (more people around) vs {df['busy_share']}%.")
    if db["footpath_share"] > df["footpath_share"] + 5:
        out.append(f"{db['footpath_share']}% has a mapped footpath vs {df['footpath_share']}%.")
    nd, nf = len(db["dark_stretches"]), len(df["dark_stretches"])
    if nf > nd:
        out.append(f"Avoids {nf - nd} dark stretch{'es' if nf - nd > 1 else ''} on the shortest route.")
    rf, rb = len(df["reports_on_route"]), len(db["reports_on_route"])
    if rf > rb:
        out.append(f"Avoids {rf - rb} community-reported unsafe spot{'s' if rf - rb > 1 else ''} (unverified reports).")
    return out or ["Slightly better lighting, footpaths or activity overall (see the factor bars)."]
