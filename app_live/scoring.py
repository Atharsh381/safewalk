"""
Route safety scoring from REAL, inspectable map data (OpenStreetMap).

There is no public, geocoded crime-incident dataset for Bengaluru, so this module does NOT claim to
predict crime. It scores the walking environment with factors from the Safetipin safety audit used by
Indian cities, each measured from OpenStreetMap evidence:

  factor     evidence                                                         unknown when
  --------   --------------------------------------------------------------   -------------------------
  light      street lamps within 30 m; lit=yes/no on the street                no lamp and no lit tag
  walk       sidewalk=*, footway/pedestrian ways, quiet streets                untagged major road
  people     shops/eateries/banks within 50 m (at night: open now)             never (0 places is a fact)
  open       openness: inside park/woods/construction or underpass after dark  never
  traffic    road danger on foot: busy road without footpath, high speed       no street data
  cctv       surveillance cameras mapped within 40 m                           never
  police     police station within 600 m                                       never
  help247    hospital or 24/7 place within 150 m                               never
  transit    bus stop / metro / rail entrance within 150 m                     never
  reports    community reports within 40 m (unverified; shown as such)         never

Unknown values count as neutral (0.5) and lower the DATA COVERAGE the app displays, so a poorly mapped
street is never presented as safe. Risk HOTSPOTS are only flagged where there is known negative
evidence (unlit, deserted at night, no footpath on a busy road, underpass, isolated land after dark).
"""
from __future__ import annotations

import math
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
ISOLATED_LAND = {("leisure", "park"), ("leisure", "garden"), ("landuse", "construction"), ("landuse", "brownfield"),
                 ("landuse", "greenfield"), ("landuse", "forest"), ("landuse", "grass"), ("landuse", "meadow"),
                 ("natural", "wood"), ("natural", "scrub")}
REPORT_WEIGHT = {"harassment": 0.35, "theft": 0.3, "isolated": 0.2, "lighting": 0.2, "dogs": 0.15,
                 "footpath": 0.1, "traffic": 0.15, "other": 0.1}
FACTORS = ["light", "walk", "people", "open", "traffic", "cctv", "police", "help247", "transit"]
# Expert prior (Safetipin audit factors), kept for reference and as the prior in tools/learn_weights.py
EXPERT_WEIGHTS_DAY = {"light": .03, "walk": .20, "people": .18, "open": .08, "traffic": .18, "cctv": .08, "police": .10,
                      "help247": .05, "transit": .10}
EXPERT_WEIGHTS_NIGHT = {"light": .25, "walk": .10, "people": .20, "open": .12, "traffic": .08, "cctv": .08, "police": .07,
                        "help247": .05, "transit": .05}
# Deployed: expert prior blended 50/50 with weights learned from 751 human-rated streets (Streetception);
# output of tools/learn_weights.py (app_live/learned_weights.json). 5-fold x5 CV: R2 0.228 -> 0.237, better in 20/25 folds.
WEIGHTS_DAY = {"light": 0.03, "walk": 0.0913, "people": 0.2679, "open": 0.1739, "traffic": 0.1069, "cctv": 0.08, "police": 0.1, "help247": 0.05, "transit": 0.1}
WEIGHTS_NIGHT = {"light": 0.1983, "walk": 0.0787, "people": 0.2309, "open": 0.1499, "traffic": 0.0922, "cctv": 0.08, "police": 0.07, "help247": 0.05, "transit": 0.05}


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



def _speed(t: dict) -> Optional[int]:
    m = re.match(r"\d+", str(t.get("maxspeed", "")))
    return int(m.group()) if m else None


def _pip(x: float, y: float, poly: List[Tuple[float, float]]) -> bool:
    inside, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]; xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


# ------------------------------------------------------------------------- index of OSM features
class Features:
    def __init__(self, overpass: dict, proj: Proj):
        self.proj = proj
        self.raw = list(overpass.get("elements", []))   # kept so more streets can be merged in (go-around routes)
        self.ways, self.lamps, self.pois = GridIndex(40), GridIndex(40), GridIndex(60)
        self.transit, self.cctv, self.help = GridIndex(100), GridIndex(60), GridIndex(100)
        self.police: List[Tuple[float, float, dict]] = []
        self.areas: List[tuple] = []          # (minx, miny, maxx, maxy, polygon, label)
        self.points: List[dict] = []          # for map layers: police, hospitals, cctv, lamps, 24/7
        self.counts = {"lamps": 0, "ways": 0, "pois": 0, "transit": 0, "police": 0, "cctv": 0, "areas": 0}
        seen = set()
        for e in overpass.get("elements", []):
            k = (e.get("type"), e.get("id"))
            if k in seen:
                continue
            seen.add(k)
            t = e.get("tags", {}) or {}
            if e.get("type") == "node":
                ll = (e["lat"], e["lon"]); x, y = proj.xy(ll)
                self._point(x, y, t, ll)
            elif e.get("type") == "way" and e.get("geometry"):
                lls = [(p["lat"], p["lon"]) for p in e["geometry"]]
                g = [proj.xy(p) for p in lls]
                if "highway" in t:
                    self.counts["ways"] += 1
                    for i in range(len(g) - 1):
                        self.ways.add_segment(*g[i], *g[i + 1], t)
                    continue
                label = next((f"{a}={b}" for a, b in ISOLATED_LAND if t.get(a) == b), None)
                if label and len(g) >= 4 and g[0] == g[-1]:
                    xs = [p[0] for p in g]; ys = [p[1] for p in g]
                    self.areas.append((min(xs), min(ys), max(xs), max(ys), g, t.get("name") or label))
                    self.counts["areas"] += 1
                elif t.get("amenity") in ("police", "hospital"):
                    cx = sum(p[0] for p in g) / len(g); cy = sum(p[1] for p in g) / len(g)
                    cl = (sum(p[0] for p in lls) / len(lls), sum(p[1] for p in lls) / len(lls))
                    self._point(cx, cy, t, cl)

    def _point(self, x, y, t, ll):
        kind = None
        if t.get("highway") == "street_lamp":
            self.lamps.add_point(x, y, t); self.counts["lamps"] += 1; kind = "lamp"
        elif t.get("highway") == "bus_stop" or t.get("railway") in ("station", "subway_entrance") \
                or t.get("public_transport") == "station" or t.get("amenity") == "bus_station":
            self.transit.add_point(x, y, t); self.counts["transit"] += 1
        if t.get("man_made") == "surveillance":
            self.cctv.add_point(x, y, t); self.counts["cctv"] += 1; kind = "cctv"
        if t.get("amenity") == "police":
            self.police.append((x, y, t)); self.counts["police"] += 1; kind = "police"
        if t.get("amenity") == "hospital" or t.get("opening_hours") == "24/7":
            self.help.add_point(x, y, t); kind = kind or ("hospital" if t.get("amenity") == "hospital" else "open247")
        if "shop" in t or t.get("amenity") in COMMERCIAL_AMENITY:
            self.pois.add_point(x, y, t); self.counts["pois"] += 1
        if kind:
            self.points.append({"kind": kind, "lat": ll[0], "lng": ll[1], "name": t.get("name", "")})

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

    def area_at(self, x: float, y: float) -> Optional[str]:
        for a in self.areas:
            if a[0] <= x <= a[2] and a[1] <= y <= a[3] and _pip(x, y, a[4]):
                return a[5]
        return None


# ------------------------------------------------------------------------- per-sample factors
def sample_factors(F: Features, x: float, y: float, when: datetime, reports_xy: list) -> dict:
    night = is_night(when.hour)
    way = F.nearest_way(x, y) or {}
    hw = way.get("highway", "")
    f: Dict[str, Optional[float]] = {}
    neg: List[str] = []                       # KNOWN negative evidence (used for hotspots)

    lamps = F.count_points(F.lamps, x, y, 30)
    lit = way.get("lit")
    if lamps:
        f["light"] = 1.0
    elif lit in ("yes", "24/7", "automatic", "limited"):
        f["light"] = 1.0 if lit != "limited" else 0.6
    elif lit == "no":
        f["light"] = 0.0
        if night:
            neg.append("Street is mapped as unlit")
    else:
        f["light"] = None

    sw = way.get("sidewalk") or way.get("sidewalk:both") or ""
    if hw in PED:
        f["walk"] = 1.0
    elif sw in ("both", "left", "right", "yes", "separate"):
        f["walk"] = 1.0
    elif sw in ("no", "none"):
        f["walk"] = 0.25; neg.append("No footpath (mapped)")
    elif hw in QUIET:
        f["walk"] = 0.7
    elif hw in ISOLATED:
        f["walk"] = 0.4
    else:
        f["walk"] = None

    if night:
        on = F.count_points(F.pois, x, y, 50, lambda t: open_at(t.get("opening_hours", ""), when) is True)
        unk = F.count_points(F.pois, x, y, 50, lambda t: open_at(t.get("opening_hours", ""), when) is None)
        p = min(1.0, (on + 0.35 * unk) / 4.0)
        if hw in MAJOR:
            p = max(p, 0.35)
        f["people"] = p
        if on + unk == 0 and hw and hw not in MAJOR:
            neg.append("No shops or eateries nearby: likely deserted at night")
    else:
        p = min(1.0, F.count_points(F.pois, x, y, 50) / 4.0)
        f["people"] = max(p, 0.5) if hw in MAJOR else p

    area = F.area_at(x, y)
    tunnel = way.get("tunnel") in ("yes", "building_passage") or way.get("covered") == "yes" or way.get("footway") == "underpass"
    if tunnel:
        f["open"] = 0.1 if night else 0.4; neg.append("Underpass / tunnel")
    elif area and night:
        f["open"] = 0.2; neg.append(f"Through {area} after dark")
    elif area:
        f["open"] = 0.8
    else:
        f["open"] = 1.0

    spd = _speed(way)
    if hw in PED:
        f["traffic"] = 1.0
    elif hw in QUIET:
        f["traffic"] = 0.9
    elif hw in ISOLATED:
        f["traffic"] = 0.8
    elif hw in MAJOR:
        tr = 0.8 if sw in ("both", "left", "right", "yes", "separate") else 0.2 if sw in ("no", "none") else 0.45
        if spd and spd >= 50:
            tr -= 0.1
        f["traffic"] = max(0.0, tr)
        if sw in ("no", "none"):
            neg.append("Busy road without footpath")
    elif hw:
        f["traffic"] = 0.6
    else:
        f["traffic"] = None

    f["cctv"] = 1.0 if F.count_points(F.cctv, x, y, 40) else 0.0
    f["police"] = 1.0 if any((p[0] - x) ** 2 + (p[1] - y) ** 2 < 600 ** 2 for p in F.police) else 0.0
    f["help247"] = 1.0 if F.count_points(F.help, x, y, 150) else 0.0
    f["transit"] = 1.0 if F.count_points(F.transit, x, y, 150) else 0.0

    pen, hits = 0.0, []
    for rx, ry, rep in reports_xy:
        if (rx - x) ** 2 + (ry - y) ** 2 <= 40 ** 2:
            pen += REPORT_WEIGHT.get(rep["category"], 0.1) * min(1.0, 0.5 + 0.25 * rep.get("confirms", 1))
            hits.append(rep["id"])
    return {"f": f, "neg": neg, "report_penalty": min(0.5, pen), "report_ids": hits, "hw": hw, "night": night,
            "src": {"light": "lamps" if lamps else ("lit=" + lit if lit else "no lighting data")}}


def score_sample(s: dict, fill: float = 0.5) -> float:
    """Weighted factor sum; an unknown factor counts as `fill` (0.5 = neutral; 0.25 / 0.75 give the range)."""
    W = WEIGHTS_NIGHT if s["night"] else WEIGHTS_DAY
    tot = sum(W[k] * (s["f"][k] if s["f"][k] is not None else fill) for k in W)
    if s.get("audit") is not None:          # an audit point here: blend in the auditors' own overall rating
        tot = 0.5 * tot + 0.5 * s["audit"]
    return max(0.0, min(1.0, tot - s["report_penalty"]))


AUDIT_R = 50.0    # an audit point describes the street within 50 m of it (Safetipin audits every 50 m)
AUDIT_NEG = {"light": "Audit: poorly lit", "walk": "Audit: poor or no footpath", "people": "Audit: deserted",
             "open": "Audit: hidden / enclosed spot", "traffic": "Audit: dangerous traffic"}


def audit_index(audits: list, proj: Proj):
    g = GridIndex(AUDIT_R)
    for a in audits or []:
        g.add_point(*proj.xy((a["lat"], a["lng"])), a)
    return g


def apply_audit(s: dict, g, x: float, y: float) -> None:
    """Observed audit values replace the map-derived factor values near the audit point (real observation beats
    inference); poor values become known negative evidence, so they can form risk hotspots."""
    best, bd = None, AUDIT_R * AUDIT_R
    for px, py, a in g.near(x, y, AUDIT_R):
        d = (px - x) ** 2 + (py - y) ** 2
        if d <= bd:
            best, bd = a, d
    if best is None:
        return
    for k, v in best["f"].items():
        if v is None or k not in s["f"]:
            continue
        s["f"][k] = v
        if v <= 0.3 and (k != "light" or s["night"]):
            s["neg"].append(AUDIT_NEG[k])
    s["audit"] = best["safety"]; s["audit_id"] = best["id"]


OBS_NEG = {"light": "Walker answer: not lit", "walk": "Walker answer: no usable footpath"}


def obs_index(obs: list, proj: Proj):
    g = GridIndex(AUDIT_R)
    for o in obs or []:
        g.add_point(*proj.xy((o["lat"], o["lng"])), o)
    return g


def apply_obs(s: dict, g, x: float, y: float) -> None:
    """A walker's own yes/no answer (e.g. "is this street lit?") overrides that one factor within 50 m."""
    best = {}
    for px, py, o in g.near(x, y, AUDIT_R):
        d = (px - x) ** 2 + (py - y) ** 2
        if d <= AUDIT_R * AUDIT_R and (o["factor"] not in best or d < best[o["factor"]][0]):
            best[o["factor"]] = (d, o)
    for k, (_, o) in best.items():
        if k in s["f"]:
            s["f"][k] = o["value"]
            if o["value"] <= 0.3 and (k != "light" or s["night"]):
                s["neg"].append(OBS_NEG[k])
            s.setdefault("obs_ids", []).append(o["id"])


ASK_FACTORS = {"light": "Is this street well lit at night?", "walk": "Is there a usable footpath here?"}
ASK_MIN_M = 60.0     # a question is about one street-sized piece: 60-250 m of unknown data
ASK_MAX_M = 250.0


def unknown_stretches(rows: list, night: bool, limit: int = 12) -> list:
    """Street-sized pieces (60-250 m) where a key factor is unknown, with the route score if the answer were bad
    or good, and the points (every 80 m) one answer should cover. Lighting only matters at night."""
    ws = [r["w"] for r in rows]
    out = []
    for k in (("light", "walk") if night else ("walk",)):
        i = 0
        while i < len(rows):
            if rows[i]["f"][k] is not None:
                i += 1; continue
            j, L = i, 0.0
            while j < len(rows) and rows[j]["f"][k] is None and L + rows[j]["w"] <= ASK_MAX_M:
                L += rows[j]["w"]; j += 1
            if j == i:                                   # a single sample longer than the cap
                L += rows[j]["w"]; j += 1
            run = range(i, j)
            if L >= ASK_MIN_M:
                res = {}
                for v, name in ((0.0, "if_bad"), (1.0, "if_good")):
                    vals = [r["score"] for r in rows]
                    for t in run:
                        r2 = dict(rows[t]); r2["f"] = dict(rows[t]["f"]); r2["f"][k] = v
                        vals[t] = score_sample(r2) * rows[t]["kinc"]
                    res[name] = round(100 * risk_averse(vals, ws))
                mid = rows[(i + j - 1) // 2]
                pts, last = [], None
                for t in run:
                    if last is None or rows[t]["d"] - last >= 80:
                        pts.append([round(rows[t]["p"][0], 6), round(rows[t]["p"][1], 6)]); last = rows[t]["d"]
                out.append({"factor": k, "from_m": round(rows[i]["d"]), "to_m": round(rows[j - 1]["d"]), "length_m": round(L),
                            "lat": round(mid["p"][0], 6), "lng": round(mid["p"][1], 6), "points": pts, **res})
            i = j
    out.sort(key=lambda u: -(u["if_good"] - u["if_bad"]))
    return out[:limit]


CVAR_ALPHA = 0.20   # the worst 20% of the route's length
CVAR_LAMBDA = 0.5   # route score = (1 - lambda) * mean + lambda * CVaR


def cvar_low(vals: list, weights: list, alpha: float = CVAR_ALPHA) -> float:
    """Length-weighted mean of the worst `alpha` share of the route (lower tail CVaR of the safety score)."""
    L = sum(weights) or 1.0
    need, acc, tot = alpha * L, 0.0, 0.0
    for v, w in sorted(zip(vals, weights)):
        take = min(w, need - acc)
        if take <= 0:
            break
        tot += v * take; acc += take
    return tot / acc if acc else 0.0


def risk_averse(vals: list, weights: list) -> float:
    """Risk-averse route score: a short dangerous stretch cannot be averaged away by a long safe one
    (CVaR, as in risk-averse shortest-path routing)."""
    L = sum(weights) or 1.0
    mean = sum(v * w for v, w in zip(vals, weights)) / L
    return (1 - CVAR_LAMBDA) * mean + CVAR_LAMBDA * cvar_low(vals, weights)


# ------------------------------------------------------------------------- demo incident field
def incident_field(sites: list, proj: Proj, sigma: float = 120.0):
    """Risk from (demo) incident sites: E(p) = sum_s risk_s * exp(-d^2 / 2 sigma^2), within 3 sigma."""
    g = GridIndex(3 * sigma)
    for st in sites:
        x, y = proj.xy((st["lat"], st["lng"]))
        g.add_point(x, y, st)
    two_s2, r = 2 * sigma * sigma, 3 * sigma

    def E(x: float, y: float) -> float:
        tot = 0.0
        for px, py, st in g.near(x, y, r):
            d2 = (px - x) ** 2 + (py - y) ** 2
            if d2 <= r * r:
                tot += st["risk"] * math.exp(-d2 / two_s2)
        return tot
    return E


PASS_M = 60.0     # a route "passes through" an incident site if it comes within 60 m (about one block)


def is_hot(s: dict) -> bool:
    """Same rule as the map's risk hotspots: low score AND known negative evidence (or a community report)."""
    strong = [r for r in s["neg"] if not r.startswith("No shops")]
    return bool(strong or s["report_ids"]) and s["base"] < 0.5


def _score_block(rows: list, L: float) -> dict:
    """Score v2: risk-averse (mean + worst-20% CVaR), with a range from unknown data and a confidence label."""
    ws = [r["w"] for r in rows]
    sc = risk_averse([r["score"] for r in rows], ws)
    lo, hi = risk_averse([r["lo"] for r in rows], ws), risk_averse([r["hi"] for r in rows], ws)
    width = round(100 * hi) - round(100 * lo)
    return {"score": round(100 * sc),
            "score_mean": round(100 * sum(r["w"] * r["score"] for r in rows) / L),
            "score_worst20": round(100 * cvar_low([r["score"] for r in rows], ws)),
            "score_range": [round(100 * lo), round(100 * hi)],
            "confidence": "high" if width <= 8 else "medium" if width <= 16 else "low"}


def area_score(F: Features, center: Tuple[float, float], when: datetime, reports: list, radius: float = 300.0,
               step: float = 40.0, incidents: Optional[list] = None, audits: Optional[list] = None,
               observations: Optional[list] = None) -> Optional[dict]:
    """Safety score of the streets around a place: every mapped street point on a 40 m grid within `radius`,
    scored like a route (same factors, audits, incidents; risk-averse mean + worst 20%, range, confidence)."""
    pr = F.proj
    cx, cy = pr.xy(center)
    reps = [(*pr.xy((r["lat"], r["lng"])), r) for r in reports]
    E = incident_field(incidents, pr) if incidents else None
    AG = audit_index(audits, pr) if audits else None
    OG = obs_index(observations, pr) if observations else None
    rows = []
    n = int(radius // step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = cx + i * step, cy + j * step
            if (i * step) ** 2 + (j * step) ** 2 > radius * radius or F.nearest_way(x, y, 20) is None:
                continue
            smp = sample_factors(F, x, y, when, reps)
            if AG is not None:
                apply_audit(smp, AG, x, y)
            if OG is not None:
                apply_obs(smp, OG, x, y)
            k = 1 - incident_penalty(E(x, y) if E else 0.0)
            smp["base"] = score_sample(smp); smp["score"] = smp["base"] * k
            smp["lo"], smp["hi"] = score_sample(smp, 0.25) * k, score_sample(smp, 0.75) * k
            smp["w"] = 1.0
            rows.append(smp)
    if not rows:
        return None
    L = float(len(rows))
    avg = lambda k: sum((r["f"][k] if r["f"][k] is not None else 0.0) for r in rows) / L
    known = lambda k: sum(r["f"][k] is not None for r in rows) / L
    return {**_score_block(rows, L), "points": len(rows), "radius_m": radius,
            "hotspots": sum(is_hot(r) for r in rows), "night": is_night(when.hour),
            "factors": {k: round(100 * avg(k)) for k in FACTORS},
            "coverage": {k: round(100 * known(k)) for k in ("light", "walk", "traffic")}}


def route_hotspots(rows: list) -> list:
    """Risk hotspots the route walks through: consecutive flagged samples merged into one spot (its worst point)."""
    out, cur = [], None
    for r in rows:
        if is_hot(r):
            if cur is None or r["base"] < cur["base"]:
                cur = r
        elif cur is not None:
            out.append(cur); cur = None
    if cur is not None:
        out.append(cur)
    return [{"lat": round(r["p"][0], 6), "lng": round(r["p"][1], 6), "at_m": round(r["d"]),
             "level": "high" if r["base"] < 0.35 else "medium",
             "reasons": [n for n in r["neg"] if not n.startswith("No shops")] or ["Community report (unverified)"]} for r in out]


def incident_penalty(e: float) -> float:
    return 0.6 * (1 - math.exp(-e / 2))


# ------------------------------------------------------------------------- route scoring
def score_route(coords: Sequence[Tuple[float, float]], F: Features, when: datetime, reports: list,
                step: float = 20.0, incidents: Optional[list] = None, audits: Optional[list] = None,
                observations: Optional[list] = None) -> dict:
    pr = F.proj
    reps = [(*pr.xy((r["lat"], r["lng"])), r) for r in reports]
    E = incident_field(incidents, pr) if incidents else None
    AG = audit_index(audits, pr) if audits else None
    OG = obs_index(observations, pr) if observations else None
    rows = []
    for p, d, w in sample_path(coords, step):
        x, y = pr.xy(p)
        s = sample_factors(F, x, y, when, reps)
        if AG is not None:
            apply_audit(s, AG, x, y)
        if OG is not None:
            apply_obs(s, OG, x, y)
        s["inc"] = E(x, y) if E else 0.0
        s["base"] = score_sample(s)
        k = 1 - incident_penalty(s["inc"]); s["kinc"] = k
        s["score"] = s["base"] * k; s["d"], s["w"], s["p"] = d, w, p   # proportional: never floors at 0
        s["lo"], s["hi"] = score_sample(s, 0.25) * k, score_sample(s, 0.75) * k
        rows.append(s)
    L = sum(r["w"] for r in rows) or 1.0
    avg = lambda k: sum(r["w"] * (r["f"][k] if r["f"][k] is not None else 0) for r in rows) / L
    known = lambda k: sum(r["w"] for r in rows if r["f"][k] is not None) / L
    share = lambda pred: round(100 * sum(r["w"] for r in rows if pred(r)) / L)
    night = is_night(when.hour)

    def runs(pred, min_len):
        out, start, length, last = [], None, 0.0, None
        for r in rows + [None]:
            if r is not None and pred(r):
                if start is None:
                    start, length = r, 0.0
                length += r["w"]; last = r
            elif start is not None:
                if length >= min_len:
                    out.append({"from_m": round(start["d"]), "to_m": round(last["d"]), "length_m": round(length),
                                "lat": start["p"][0], "lng": start["p"][1]})
                start = None
        return out

    dark = runs(lambda r: r["f"]["light"] == 0.0 or (r["f"]["light"] is None and r["hw"] not in MAJOR
                                                      and r["f"]["people"] < 0.25), 80) if night else []
    isolated = runs(lambda r: r["f"]["people"] < 0.15 and r["hw"] not in MAJOR, 150) if night else []
    unsafe = runs(lambda r: r["f"]["open"] <= 0.2 or (r["f"]["traffic"] is not None and r["f"]["traffic"] <= 0.2), 40)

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

    passed = []
    if incidents:
        for st in incidents:
            sx, sy = pr.xy((st["lat"], st["lng"]))
            dmin = min(math.hypot(sx - pr.xy(r["p"])[0], sy - pr.xy(r["p"])[1]) for r in rows)
            if dmin <= PASS_M:
                passed.append({"id": st["id"], "n": st["n"], "level": st["level"], "lat": st["lat"], "lng": st["lng"],
                               "at_m": round(min(rows, key=lambda r: math.hypot(sx - pr.xy(r["p"])[0], sy - pr.xy(r["p"])[1]))["d"])})
        passed.sort(key=lambda q: q["at_m"])
    hot = route_hotspots(rows)
    au = {}
    for r in rows:
        if r.get("audit_id"):
            au[r["audit_id"]] = r["audit"]
    return {
        "unknowns": unknown_stretches(rows, is_night(when.hour)),
        "observations_used": len({i for r in rows for i in r.get("obs_ids", [])}),
        "audits": {"points": len(au), "poor": sum(v < 0.45 for v in au.values()),
                   "good": sum(v >= 0.7 for v in au.values())} if audits else None,
        **_score_block(rows, L),
        "hotspots": hot, "hotspots_high": sum(h["level"] == "high" for h in hot),
        "incidents": {"sites": passed, "count": sum(q["n"] for q in passed), "high": sum(q["level"] == "high" for q in passed),
                      "exposure": round(sum(r["w"] * r["inc"] for r in rows) / 1000, 2)} if incidents else None,
        "factors": {k: round(100 * avg(k)) for k in FACTORS},
        "coverage": {k: round(100 * known(k)) for k in ("light", "walk", "traffic")},
        "dark_stretches": dark, "isolated_stretches": isolated, "unsafe_stretches": unsafe,
        "reports_on_route": sorted({i for r in rows for i in r["report_ids"]}),
        "lit_share": share(lambda r: (r["f"]["light"] or 0) >= 0.75),
        "footpath_share": share(lambda r: (r["f"]["walk"] or 0) >= 0.75),
        "busy_share": share(lambda r: r["f"]["people"] >= 0.5),
        "cctv_share": share(lambda r: r["f"]["cctv"] == 1.0),
        "pieces": [{"band": p["band"], "coords": [[round(a, 6), round(b, 6)] for a, b in p["coords"]]} for p in pieces],
        "night": night,
        "samples": [{"d": round(r["d"]), "score": round(100 * r["score"]), "light": r["f"]["light"]}
                    for r in rows[:: max(1, len(rows) // 400)]],
    }


def explain(best: dict, fastest: dict) -> List[str]:
    """Plain-language reasons, only from measured numbers."""
    if best is fastest:
        return ["The shortest route is also the best-scoring one we found."]
    b, f, out = best["safety"], fastest["safety"], []
    if b["lit_share"] > f["lit_share"] + 5:
        out.append(f"{b['lit_share']}% of it runs past good street lighting (mapped or audited) vs {f['lit_share']}% on the shortest route.")
    if b["busy_share"] > f["busy_share"] + 5:
        out.append(f"{b['busy_share']}% passes shops or busy roads (more people around) vs {f['busy_share']}%.")
    if b["footpath_share"] > f["footpath_share"] + 5:
        out.append(f"{b['footpath_share']}% has a mapped footpath vs {f['footpath_share']}%.")
    if b["cctv_share"] > f["cctv_share"] + 5:
        out.append(f"{b['cctv_share']}% is within sight of mapped CCTV vs {f['cctv_share']}%.")
    for key, word in (("dark_stretches", "dark stretch"), ("unsafe_stretches", "underpass / isolated / no-footpath stretch")):
        nd, nf = len(b[key]), len(f[key])
        if nf > nd:
            out.append(f"Avoids {nf - nd} {word}{'es' if nf - nd > 1 and word.endswith('stretch') else ''} on the shortest route.")
    rf, rb = len(f["reports_on_route"]), len(b["reports_on_route"])
    if rf > rb:
        out.append(f"Avoids {rf - rb} community-reported unsafe spot{'s' if rf - rb > 1 else ''} (unverified reports).")
    if b.get("incidents") and f.get("incidents"):
        bi, fi = b["incidents"], f["incidents"]
        if fi["count"] > bi["count"]:
            out.insert(0, f"Passes {len(bi['sites'])} incident site{'s' if len(bi['sites']) != 1 else ''} ({bi['count']} incidents) instead of "
                          f"{len(fi['sites'])} ({fi['count']} incidents) on the fastest route [demo data].")
    return out or ["Slightly better lighting, footpaths or activity overall (see the factor bars)."]


# ------------------------------------------------------------------------- risk hotspots (evidence only)
NEG_LABEL_ORDER = ["Underpass / tunnel", "Street is mapped as unlit", "Busy road without footpath",
                   "No footpath (mapped)", "No shops or eateries nearby: likely deserted at night"]


def hotspots(F: Features, bbox: Tuple[float, float, float, float], when: datetime, reports: list,
             step: float = 45.0, limit: int = 700) -> List[dict]:
    """Grid over the bbox (s, w, n, e). A point is a hotspot only if it is on a mapped street, scores low,
    AND has at least one piece of KNOWN negative evidence. Unmapped streets are never flagged."""
    s, w, n, e = bbox
    pr = F.proj
    x0, y0 = pr.xy((s, w)); x1, y1 = pr.xy((n, e))
    reps = [(*pr.xy((r["lat"], r["lng"])), r) for r in reports]
    out = []
    y = y0
    while y <= y1 and len(out) < limit:
        x = x0
        while x <= x1 and len(out) < limit:
            if F.nearest_way(x, y, 20) is not None:
                smp = sample_factors(F, x, y, when, reps)
                sc = score_sample(smp)
                strong = [r for r in smp["neg"] if not r.startswith("No shops")]   # absence of shops alone may be under-mapping
                if (strong or smp["report_ids"]) and sc < 0.5:
                    lat, lng = pr.ll(x, y)
                    neg = set(smp["neg"])
                    if "Busy road without footpath" in neg:
                        neg.discard("No footpath (mapped)")
                    reasons = sorted(neg, key=lambda t: NEG_LABEL_ORDER.index(t) if t in NEG_LABEL_ORDER else 9)
                    if smp["report_ids"]:
                        reasons.append(f"{len(smp['report_ids'])} community report(s) (unverified)")
                    out.append({"lat": round(lat, 6), "lng": round(lng, 6), "score": round(100 * sc),
                                "level": "high" if sc < 0.35 else "medium", "reasons": reasons,
                                "factors": {k: (None if v is None else round(100 * v)) for k, v in smp["f"].items()}})
            x += step
        y += step
    return out
