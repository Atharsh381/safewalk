"""
External data sources. Every function either returns REAL data from the named service or raises
SourceError -- it never fills gaps with invented values.

  * Walking routes ...... FOSSGIS OSRM foot profile (routing.openstreetmap.de), OpenStreetMap data
  * Map features ........ Overpass API (OpenStreetMap): street lamps, lit/sidewalk tags, shops, transit,
                          police, hospitals
  * Place search ........ Photon (komoot) with Nominatim as fallback, OpenStreetMap data

Responses are cached on disk (data/live_cache) so repeated requests are fast and polite to the
volunteer-run servers. For automated tests, PEDSAFE_FIXTURES points at a folder of recorded responses.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("PEDSAFE_CACHE", ROOT / "data" / "live_cache"))
UA = "pedsafe-live/2.0 (pedestrian safety routing; student project)"
OSRM_FOOT = os.environ.get("PEDSAFE_OSRM", "https://routing.openstreetmap.de/routed-foot/route/v1/foot")
OVERPASS = [u for u in os.environ.get("PEDSAFE_OVERPASS", "https://overpass-api.de/api/interpreter,"
            "https://overpass.kumi.systems/api/interpreter").split(",") if u]
PHOTON = "https://photon.komoot.io"
NOMINATIM = "https://nominatim.openstreetmap.org"
FIXTURES = os.environ.get("PEDSAFE_FIXTURES")


class SourceError(RuntimeError):
    pass


def _key(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:20]


def _cached(kind: str, key: str, ttl_s: float, fetch):
    if FIXTURES:
        f = Path(FIXTURES) / f"{kind}.json"
        if f.exists():
            data = json.loads(f.read_text())
            return data.get(key, data.get("*")) if isinstance(data, dict) and ("*" in data or key in data) else data
        raise SourceError(f"{kind}: no fixture")
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{kind}_{key}.json"
    if p.exists() and time.time() - p.stat().st_mtime < ttl_s:
        try:
            return json.loads(p.read_text())
        except Exception:
            pass
    data = fetch()
    try:
        p.write_text(json.dumps(data))
    except Exception:
        pass
    return data


def _get(url: str, timeout: float = 12.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # network, HTTP or JSON error
        raise SourceError(f"{urllib.parse.urlsplit(url).netloc}: {e}") from e


def _post(url: str, body: str, timeout: float = 30.0) -> dict:
    data = urllib.parse.urlencode({"data": body}).encode()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:
        raise SourceError(f"{urllib.parse.urlsplit(url).netloc}: {e}") from e


# ------------------------------------------------------------------------------------------ routing
def osrm_routes(points: Sequence[Tuple[float, float]], alternatives: bool = True) -> List[dict]:
    """Walking routes through `points` [(lat,lng),...]. Returns [{coords:[(lat,lng)], distance, duration, steps}]."""
    coords = ";".join(f"{p[1]:.6f},{p[0]:.6f}" for p in points)
    q = "overview=full&geometries=geojson&steps=true" + ("&alternatives=3" if alternatives else "")
    url = f"{OSRM_FOOT}/{coords}?{q}"

    def fetch():
        d = _get(url, 12)
        if d.get("code") != "Ok":
            raise SourceError(f"OSRM: {d.get('code')} {d.get('message', '')}")
        return d

    d = _cached("osrm", _key(url), 7 * 86400, fetch)
    out = []
    for r in d.get("routes", []):
        steps = []
        for leg in r.get("legs", []):
            for s in leg.get("steps", []):
                m = s.get("maneuver", {})
                steps.append({"type": m.get("type"), "modifier": m.get("modifier"),
                              "name": s.get("name") or "", "distance": s.get("distance", 0),
                              "loc": [m.get("location", [0, 0])[1], m.get("location", [0, 0])[0]]})
        out.append({"coords": [(c[1], c[0]) for c in r["geometry"]["coordinates"]],
                    "distance": r.get("distance", 0.0), "duration": r.get("duration", 0.0), "steps": steps})
    if not out:
        raise SourceError("OSRM returned no route")
    return out


# ------------------------------------------------------------------------------------------ OSM features
FEATURE_QUERY = """
[out:json][timeout:25];
(
  node["highway"="street_lamp"]{A};
  way["highway"]["highway"!~"^(motorway|motorway_link|construction|proposed|raceway|bus_guideway)$"]{A};
  node["shop"]{A};
  node["amenity"~"^(restaurant|cafe|fast_food|bank|atm|pharmacy|fuel|police|hospital|clinic|bus_station|marketplace|place_of_worship|college|school)$"]{A};
  way["amenity"~"^(police|hospital|marketplace|fuel)$"]{A};
  node["highway"="bus_stop"]{A};
  node["railway"~"^(station|subway_entrance)$"]{A};
  node["public_transport"="station"]{A};
  node["man_made"="surveillance"]{A};
  way["leisure"~"^(park|garden)$"]{A};
  way["landuse"~"^(construction|brownfield|greenfield|forest|grass|meadow)$"]{A};
  way["natural"~"^(wood|scrub)$"]{A};
);
out body geom;
"""


def overpass_features(polylines: Sequence[Sequence[Tuple[float, float]]], radius_m: int = 60) -> dict:
    """OSM elements within radius of each polyline (Overpass 'around' a line). Raw Overpass JSON."""
    parts = []
    for pl in polylines:
        parts.append(",".join(f"{p[0]:.5f},{p[1]:.5f}" for p in pl))
    # one 'around' filter per polyline, unioned
    blocks = []
    for coords in parts:
        blocks.append(FEATURE_QUERY.split("(\n", 1)[1].rsplit(");", 1)[0].replace("{A}", f"(around:{radius_m},{coords})"))
    query = "[out:json][timeout:40];\n(\n" + "\n".join(blocks) + "\n);\nout body geom;"

    def fetch():
        last = None
        for url in OVERPASS:
            try:
                return _post(url, query, 45)
            except SourceError as e:
                last = e
        raise last or SourceError("Overpass unavailable")

    d = _cached("overpass", _key(query), 3 * 86400, fetch)
    d.setdefault("_fetched", time.time())
    return d


TILE = 0.01   # degrees (~1.1 km): hotspot data is fetched and cached per tile


def overpass_tile(ty: int, tx: int) -> dict:
    """All scoring features inside one 0.01-degree tile (cached 3 days)."""
    s, w = ty * TILE, tx * TILE
    box = f"({s:.4f},{w:.4f},{s + TILE:.4f},{w + TILE:.4f})"
    body = FEATURE_QUERY.split("(\n", 1)[1].rsplit(");", 1)[0].replace("{A}", box)
    query = "[out:json][timeout:40];\n(\n" + body + "\n);\nout body geom;"

    def fetch():
        last = None
        for url in OVERPASS:
            try:
                return _post(url, query, 45)
            except SourceError as e:
                last = e
        raise last or SourceError("Overpass unavailable")
    return _cached("tile", f"{ty}_{tx}", 3 * 86400, fetch)


def nearby_help(lat: float, lng: float, radius_m: int = 2000) -> List[dict]:
    q = f"""[out:json][timeout:25];
(
  nwr["amenity"~"^(police|hospital|clinic|pharmacy|fuel)$"](around:{radius_m},{lat:.5f},{lng:.5f});
);
out center;"""
    d = _cached("help", _key(round(lat, 3), round(lng, 3), radius_m), 7 * 86400,
                lambda: _first_overpass(q))
    out = []
    for e in d.get("elements", []):
        t = e.get("tags", {})
        la = e.get("lat", e.get("center", {}).get("lat"))
        lo = e.get("lon", e.get("center", {}).get("lon"))
        if la is None:
            continue
        out.append({"kind": t.get("amenity"), "name": t.get("name") or t.get("name:en") or "",
                    "phone": t.get("phone") or t.get("contact:phone") or "",
                    "opening_hours": t.get("opening_hours", ""), "lat": la, "lng": lo,
                    "osm": f"https://www.openstreetmap.org/{e['type']}/{e['id']}"})
    return out


def _first_overpass(q: str) -> dict:
    last = None
    for url in OVERPASS:
        try:
            return _post(url, q, 30)
        except SourceError as e:
            last = e
    raise last or SourceError("Overpass unavailable")


# ------------------------------------------------------------------------------------------ search
def search_places(q: str, lat: float, lng: float, limit: int = 6) -> List[dict]:
    url = f"{PHOTON}/api/?" + urllib.parse.urlencode({"q": q, "lat": lat, "lon": lng, "limit": 12, "lang": "en"})
    try:
        d = _cached("photon", _key(url), 30 * 86400, lambda: _get(url, 8))
        res = []
        for f in d.get("features", []):
            p = f.get("properties", {})
            if p.get("countrycode", "").upper() not in ("IN", ""):
                continue
            c = f["geometry"]["coordinates"]
            sub = ", ".join(x for x in [p.get("street"), p.get("district") or p.get("locality"), p.get("city")] if x)
            res.append({"name": p.get("name") or p.get("street") or q, "detail": sub,
                        "lat": c[1], "lng": c[0], "source": "Photon / OpenStreetMap"})
        if res:
            return res[:limit]
    except SourceError:
        pass
    url = f"{NOMINATIM}/search?" + urllib.parse.urlencode(
        {"q": q, "format": "jsonv2", "limit": limit, "countrycodes": "in",
         "viewbox": f"{lng-0.3},{lat+0.3},{lng+0.3},{lat-0.3}"})
    d = _cached("nominatim", _key(url), 30 * 86400, lambda: _get(url, 10))
    return [{"name": x.get("name") or x["display_name"].split(",")[0], "detail": ", ".join(x["display_name"].split(",")[1:3]).strip(),
             "lat": float(x["lat"]), "lng": float(x["lon"]), "source": "Nominatim / OpenStreetMap"} for x in d]


def reverse(lat: float, lng: float) -> str:
    url = f"{PHOTON}/reverse?" + urllib.parse.urlencode({"lat": lat, "lon": lng, "lang": "en"})
    try:
        d = _cached("rev", _key(round(lat, 4), round(lng, 4)), 30 * 86400, lambda: _get(url, 8))
        p = d["features"][0]["properties"]
        return ", ".join(x for x in [p.get("name"), p.get("street"), p.get("district") or p.get("locality")] if x)
    except Exception:
        return f"{lat:.5f}, {lng:.5f}"
