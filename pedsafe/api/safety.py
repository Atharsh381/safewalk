"""
Two small helpers for the web app, kept out of server.py so that file barely
changes.

1. hotspot_range_places -- the From/To suggestion list, limited to places
   within `range_m` of a visible hotspot (camera risk > 0.25, the same rule the
   map uses to draw a hotspot marker). Two kinds of entry:
     * preloaded landmarks inside that range;
     * "approach points": a pair of intersections on opposite sides of a
       hotspot, kept only if the safest route between them really differs
       from the shortest one. These exist because a landmark near a hotspot
       does not guarantee a detour (Cubbon Park -> Vidhana Soudha did not).

2. nearby_help -- hospitals, police stations, fire stations and mapped fire
   extinguishers around a point, from OpenStreetMap via the Overpass API,
   cached on disk. Coverage and phone numbers are only as complete as OSM's
   volunteer mapping; the UI says so and always shows the national helplines.
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional

HOTSPOT_MIN_RISK = 0.25          # webapp drawCameras() threshold
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "pedsafe/1.0 (pedestrian-safety research prototype)"
NEARBY_CACHE_TTL_S = 7 * 86_400

#: (OSM key, value) -> kind shown in the app
FACILITY_TAGS = {
    ("amenity", "hospital"): "hospital",
    ("amenity", "police"): "police",
    ("amenity", "fire_station"): "fire_station",
    ("emergency", "fire_extinguisher"): "fire_extinguisher",
}
KIND_LABEL = {"hospital": "Hospital", "police": "Police station",
              "fire_station": "Fire station", "fire_extinguisher": "Fire extinguisher"}


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


# ---------------------------------------------------------------------------
# 1. Hotspot-range places
# ---------------------------------------------------------------------------

_PLACES_CACHE: Dict[tuple, dict] = {}


def visible_hotspots(city, min_risk: float = HOTSPOT_MIN_RISK) -> List[dict]:
    out = []
    for cid, cr in city.risk.camera_risks.items():
        if cr.risk <= min_risk or cid not in city.network.cameras:
            continue
        lat, lng = city.network.camera_latlng(cid)
        out.append({"id": cid, "risk": cr.risk, "lat": lat, "lng": lng,
                    "dominant": cr.dominant_crime()})
    out.sort(key=lambda h: -h["risk"])
    return out


def _nearest_landmark(lat: float, lng: float, landmarks: dict,
                      within_m: float = 1500.0) -> Optional[str]:
    best = min(((haversine_m(lat, lng, la, ln), n) for n, (la, ln) in landmarks.items()),
               default=None)
    return best[1] if best and best[0] <= within_m else None


def hotspot_range_places(city, range_m: float = 800.0, approach_m: float = 450.0,
                         max_hotspots: int = 10, max_detour_pct: float = 30.0) -> dict:
    """Suggestion list limited to the hotspot range. Cached per risk map."""
    from ..geo.geocode import BENGALURU_LANDMARKS
    from ..routing.recommender import recommend

    key = (id(city.risk), float(range_m), float(approach_m), int(max_hotspots))
    if key in _PLACES_CACHE:
        return _PLACES_CACHE[key]

    t0 = time.time()
    hot = visible_hotspots(city)
    net = city.network
    places: List[dict] = []

    for name, (lat, lng) in BENGALURU_LANDMARKS.items():
        if not hot:
            break
        d, h = min((haversine_m(lat, lng, h["lat"], h["lng"]), h) for h in hot)
        if d <= range_m:
            _node, snap = city.nearest_node_to_latlng(lat, lng)
            if snap <= 250:  # inside the loaded street network
                places.append({"label": name, "kind": "landmark", "lat": lat,
                               "lng": lng, "hotspot": h["id"],
                               "hotspot_risk": round(h["risk"], 3),
                               "distance_m": round(d)})

    sides = (("North", "South", 0.0, 1.0), ("East", "West", 1.0, 0.0))
    for h in hot[:max_hotspots]:
        cam = net.cameras[h["id"]]
        near = _nearest_landmark(h["lat"], h["lng"], BENGALURU_LANDMARKS)
        where = f"hotspot near {near}" if near else "hotspot"
        for s1, s2, dx, dy in sides:
            a = net.nearest_node(cam.x + dx * approach_m, cam.y + dy * approach_m)
            b = net.nearest_node(cam.x - dx * approach_m, cam.y - dy * approach_m)
            na, nb = net.nodes[a], net.nodes[b]
            # Both ends must stay inside the hotspot range.
            if (math.hypot(na.x - cam.x, na.y - cam.y) > range_m
                    or math.hypot(nb.x - cam.x, nb.y - cam.y) > range_m or a == b):
                continue
            try:
                rec = recommend(net, city.risk, a, b, cfg=city.config.routing,
                                strategy="detour_budget", max_detour_pct=max_detour_pct,
                                now=city.reference_time)
            except ValueError:
                continue
            red = rec.comparison.exposure_reduction_pct
            if rec.comparison.is_same_route or red < 2.0:
                continue
            for node, side in ((a, s1), (b, s2)):
                lat, lng = net.node_latlng(node)
                places.append({
                    "label": f"{side} of {where} ({h['id']})", "kind": "approach",
                    "lat": round(lat, 6), "lng": round(lng, 6), "hotspot": h["id"],
                    "hotspot_risk": round(h["risk"], 3),
                    "distance_m": round(math.hypot(net.nodes[node].x - cam.x,
                                                   net.nodes[node].y - cam.y)),
                    "pair_risk_reduction_pct": round(red, 1),
                })
            break  # one demonstrating pair per hotspot is enough

    result = {"range_m": range_m, "min_hotspot_risk": HOTSPOT_MIN_RISK,
              "n_hotspots": len(hot), "places": places,
              "computed_s": round(time.time() - t0, 2)}
    _PLACES_CACHE.clear()  # one risk map at a time
    _PLACES_CACHE[key] = result
    return result


# ---------------------------------------------------------------------------
# 2. Nearby help (OpenStreetMap / Overpass)
# ---------------------------------------------------------------------------

def overpass_query(lat: float, lng: float, radius_m: int) -> str:
    parts = "".join(f'nwr(around:{radius_m},{lat:.6f},{lng:.6f})["{k}"="{v}"];'
                    for k, v in FACILITY_TAGS)
    return f"[out:json][timeout:25];({parts});out center tags;"


def _http_post(url: str, query: str, timeout_s: float = 30.0) -> dict:
    body = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request(url, data=body, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_overpass(data: dict) -> List[dict]:
    out = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        kind = next((k for (key, val), k in FACILITY_TAGS.items()
                     if tags.get(key) == val), None)
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lng = el.get("lon", el.get("center", {}).get("lon"))
        if kind is None or lat is None or lng is None:
            continue
        out.append({
            "kind": kind, "kind_label": KIND_LABEL[kind],
            "name": tags.get("name:en") or tags.get("name") or KIND_LABEL[kind],
            "lat": float(lat), "lng": float(lng),
            "phone": tags.get("phone") or tags.get("contact:phone"),
            "emergency": tags.get("emergency") == "yes",
            "osm": f"{el.get('type', 'node')}/{el.get('id')}",
        })
    return out


def nearby_help(lat: float, lng: float, radius_m: int, cache_path: Path,
                fetch: Optional[Callable[[str, str], dict]] = None,
                per_kind: int = 5) -> dict:
    """Closest facilities of each kind. Raises RuntimeError if OSM is unreachable."""
    key = f"{lat:.3f},{lng:.3f},{int(radius_m)}"
    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except (OSError, json.JSONDecodeError):
            cache = {}
    hit = cache.get(key)
    if hit and time.time() - hit.get("fetched_at", 0) < NEARBY_CACHE_TTL_S:
        items, source = hit["items"], "cache"
    else:
        try:
            data = (fetch or _http_post)(OVERPASS_URL, overpass_query(lat, lng, radius_m))
        except Exception as exc:  # network, HTTP, JSON
            raise RuntimeError(f"OpenStreetMap lookup failed: {exc}") from exc
        items, source = parse_overpass(data), "openstreetmap"
        cache[key] = {"fetched_at": time.time(), "items": items}
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache))
        except OSError:
            pass

    for it in items:
        it["distance_m"] = round(haversine_m(lat, lng, it["lat"], it["lng"]))
    items = sorted(items, key=lambda i: i["distance_m"])
    by_kind: Dict[str, List[dict]] = {}
    for it in items:
        by_kind.setdefault(it["kind"], [])
        if len(by_kind[it["kind"]]) < per_kind:
            by_kind[it["kind"]].append(it)
    closest = [v[0] for v in by_kind.values() if v]
    closest.sort(key=lambda i: i["distance_m"])
    return {"lat": lat, "lng": lng, "radius_m": radius_m, "source": source,
            "closest": closest, "by_kind": by_kind,
            "note": "From OpenStreetMap volunteer data: coverage and phone "
                    "numbers may be incomplete or out of date."}
