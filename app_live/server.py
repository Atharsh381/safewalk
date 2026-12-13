"""
PedSafe Live -- real-world pedestrian safety routing for Indian cities (Bengaluru by default).

Run locally:   uvicorn app_live.server:app --reload            (from the project root)
On Render:     uvicorn app_live.server:app --host 0.0.0.0 --port $PORT

Optional env:  PEDSAFE_DATA_DIR      where community reports are stored (use a persistent disk)
"""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import sources, store
from .geo import Proj, haversine, overlap_ratio, path_length, simplify
from .offline_router import graph
from .scoring import ASK_FACTORS, FACTORS, Features, area_score, explain, hotspots, score_route

HERE = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")
CENTER = {"lat": 12.9716, "lng": 77.5946, "name": "Bengaluru"}
MAX_WALK_M = 10_000
HELPLINES = [
    {"number": "112", "label": "Emergency (police, fire, ambulance)"},
    {"number": "100", "label": "Police"},
    {"number": "1091", "label": "Women helpline"},
    {"number": "108", "label": "Ambulance"},
    {"number": "1098", "label": "Child helpline"},
]

app = FastAPI(title="PedSafe Live", docs_url="/api/docs")
# The GitHub Pages build calls this server for community reports and live sharing.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
_pool = ThreadPoolExecutor(8)


# ------------------------------------------------------------------------------------------ pages
@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/s/{sid}")
def share_page(sid: str):
    return FileResponse(HERE / "static" / "share.html")


@app.get("/manifest.webmanifest")
def manifest():
    return JSONResponse({
        "id": "/", "name": "PedSafe: walk safer", "short_name": "PedSafe", "start_url": "/?source=app",
        "scope": "/", "display": "standalone", "orientation": "portrait",
        "background_color": "#ffffff", "theme_color": "#0f766e", "categories": ["navigation", "lifestyle"],
        "description": "Safer walking routes from real street-lighting, footpath and open-shop data, with SOS, "
                       "live location sharing, check-in timer and fake call.",
        "icons": [{"src": "/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
                  {"src": "/static/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}],
        "shortcuts": [{"name": "SOS", "url": "/?sos=1"}, {"name": "Share live location", "url": "/?share=1"}]},
        media_type="application/manifest+json")


@app.get("/sw.js")
def service_worker():
    return FileResponse(HERE / "static" / "sw.js", media_type="application/javascript",
                        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"})


@app.get("/.well-known/assetlinks.json")
def assetlinks():
    """Digital Asset Links for the Android app made with PWABuilder (put the file in static/.well-known/)."""
    f = HERE / "static" / ".well-known" / "assetlinks.json"
    if not f.exists():
        raise HTTPException(404, "assetlinks.json not added yet")
    return FileResponse(f, media_type="application/json")


@app.get("/privacy")
@app.get("/privacy.html")
def privacy():
    return FileResponse(HERE / "static" / "privacy.html")


@app.get("/api/config")
def config() -> dict:
    return {"map": "MapLibre + OpenFreeMap (no API key)", "center": CENTER, "helplines": HELPLINES,
            "report_categories": store.CATEGORIES}


@app.get("/api/demo-incidents")
def demo_incidents():
    return FileResponse(DEMO, media_type="application/json")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "time": time.time()}


# ------------------------------------------------------------------------------------------ search
@app.get("/api/search")
def search(q: str = Query(..., min_length=2, max_length=120), lat: float = CENTER["lat"], lng: float = CENTER["lng"]):
    try:
        return {"results": sources.search_places(q, lat, lng)}
    except sources.SourceError as e:
        raise HTTPException(503, f"Place search is unavailable right now ({e}). Tap the map to pick a point.")


@app.get("/api/reverse")
def reverse(lat: float, lng: float):
    return {"name": sources.reverse(lat, lng)}


# ------------------------------------------------------------------------------------------ routing
class LL(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    name: Optional[str] = None


class RouteReq(BaseModel):
    origin: LL
    destination: LL
    when: Optional[str] = None          # ISO local time; default now (IST)
    max_detour: float = Field(0.35, ge=0.0, le=1.0)
    demo: bool = False                  # include the simulated incident layer (research dataset)
    incidents: Optional[List[dict]] = None   # demo sites assigned by the client (static/assign.js)
    audits: Optional[List[dict]] = None      # demo street-audit points assigned by the client (real ratings, simulated place)
    observations: Optional[List[dict]] = None   # the walker's own yes/no answers (lit? footpath?), kept on their device


def _via_points(a, b) -> List[tuple]:
    """Points beside the straight line, so the router proposes genuinely different streets."""
    pr = Proj(a[0], a[1])
    ax, ay = pr.xy(a); bx, by = pr.xy(b)
    d = math.hypot(bx - ax, by - ay)
    if d < 300:
        return []
    nx, ny = -(by - ay) / d, (bx - ax) / d
    out = []
    for f, off in ((0.5, 0.22), (0.5, -0.22), (0.35, 0.14), (0.65, -0.14)):
        mx, my = ax + (bx - ax) * f, ay + (by - ay) * f
        out.append(pr.ll(mx + nx * off * d, my + ny * off * d))
    return out


DEMO = HERE / "static" / "demo_incidents.json"


def demo_sites() -> list:
    try:
        return json.loads(DEMO.read_text())["sites"]
    except Exception:
        return []


def _avoid_points(a, b, sites) -> List[tuple]:
    """Risk-aware candidates: for incident sites near the direct line, ask the router to go around them."""
    pr = Proj(a[0], a[1]); ax, ay = pr.xy(a); bx, by = pr.xy(b)
    dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy or 1.0; L = math.sqrt(L2); nx, ny = -dy / L, dx / L
    near = []
    for st in sites:
        if st["level"] == "low":
            continue
        sx, sy = pr.xy((st["lat"], st["lng"]))
        t = ((sx - ax) * dx + (sy - ay) * dy) / L2
        if 0.05 < t < 0.95 and abs((sx - ax) * nx + (sy - ay) * ny) < 300:
            near.append((st["risk"], sx, sy))
    out = []
    for _, sx, sy in sorted(near, reverse=True)[:2]:
        for side in (1, -1):
            out.append(pr.ll(sx + side * nx * 380, sy + side * ny * 380))
    return out


def _candidates(a, b, sites=None) -> tuple:
    jobs = [_pool.submit(sources.osrm_routes, [a, b], True)]
    jobs += [_pool.submit(sources.osrm_routes, [a, v, b], False) for v in _via_points(a, b) + (_avoid_points(a, b, sites) if sites else [])]
    routes, errors = [], []
    for j in jobs:
        try:
            routes += j.result()
        except sources.SourceError as e:
            errors.append(str(e))
    router = "FOSSGIS OSRM (foot profile, OpenStreetMap data)"
    if not routes:
        g = graph()
        if g and g.covers(a) and g.covers(b):
            from .scoring import incident_field
            routes = g.routes(a, b, risk=incident_field(sites, g.proj) if sites else None)
            router = "Offline: cached OpenStreetMap network of central Bengaluru (approximate geometry)"
        if not routes:
            raise HTTPException(503, "The walking-route service is unreachable and this trip is outside the offline "
                                     "map. Please try again in a minute. " + (errors[0] if errors else ""))
    # drop loops created by via points (much longer than the direct route) and near-duplicates
    routes.sort(key=lambda r: r["distance"])
    base = routes[0]["distance"]
    keep = []
    for r in routes:
        if r["distance"] > base * 1.8:
            continue
        if any(overlap_ratio(r["coords"], k["coords"]) > 0.88 and overlap_ratio(k["coords"], r["coords"]) > 0.88 for k in keep):
            continue
        keep.append(r)
        if len(keep) >= 6:
            break
    return keep, router


def _via_route(points) -> List[dict]:
    """One walking route through waypoints: OSRM, or the offline graph when OSRM is unreachable."""
    try:
        return sources.osrm_routes(list(points), False)
    except sources.SourceError:
        g = graph()
        if g and all(g.covers(p) for p in points):
            r = g.via(points)
            return [r] if r else []
        return []


def _blockers(item) -> List[dict]:
    """Spots the route walks through that a safer route should go around: demo incident sites (high/medium)
    first, by risk, then high-level risk hotspots from street data."""
    s = item["safety"] or {}
    inc = [dict(q, kind="incident") for q in ((s.get("incidents") or {}).get("sites") or []) if q["level"] != "low"]
    inc.sort(key=lambda q: (q["level"] != "high", -q["n"]))
    hot = sorted((dict(h, kind="hotspot") for h in (s.get("hotspots") or [])), key=lambda h: h["level"] != "high")
    return inc + hot


GO_AROUND = ((120, 250), "ring150", "ring300", (500,))   # per attempt at the same spot: sideways offsets (m) or a ring
GO_ROUNDS = 4


def _avoid_around(coords, spots, pr, offsets=(250,)) -> List[list]:
    """Waypoint lists for go-around routes: beside each spot, perpendicular to the route's direction there
    (both sides, each offset), plus one route that sidesteps ALL the spots on the same side."""
    xy = [pr.xy(p) for p in coords]
    cum = [0.0]
    for k in range(1, len(xy)):
        cum.append(cum[-1] + math.hypot(xy[k][0] - xy[k - 1][0], xy[k][1] - xy[k - 1][1]))

    def anchor(at):   # a point of this route at distance `at`: keeps the rest of the route as it is
        if at < 150 or at > cum[-1] - 150:
            return []
        k = next(k for k in range(len(cum)) if cum[k] >= at)
        return [coords[k]]
    if isinstance(offsets, str):   # ring: 8 waypoints around the spot, direction-free (junctions, bends)
        rad = float(offsets[4:]); out = []
        for sp in spots:
            sx, sy = pr.xy((sp["lat"], sp["lng"]))
            i = min(range(len(xy)), key=lambda k: (xy[k][0] - sx) ** 2 + (xy[k][1] - sy) ** 2)
            for t in range(8):
                ang = t * math.pi / 4
                out.append(anchor(cum[i] - rad - 250) + [pr.ll(sx + rad * math.cos(ang), sy + rad * math.sin(ang))] + anchor(cum[i] + rad + 250))
        return out
    out, side_pts = [], {(o, sd): [] for o in offsets for sd in (1, -1)}
    for sp in spots:
        sx, sy = pr.xy((sp["lat"], sp["lng"]))
        i = min(range(len(xy)), key=lambda k: (xy[k][0] - sx) ** 2 + (xy[k][1] - sy) ** 2)
        j0, j1 = max(0, i - 3), min(len(xy) - 1, i + 3)
        dx, dy = xy[j1][0] - xy[j0][0], xy[j1][1] - xy[j0][1]
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L, dx / L
        tx, ty = dx / L, dy / L
        for off in offsets:
            for side in (1, -1):
                v = pr.ll(sx + side * nx * off, sy + side * ny * off)
                pre = pr.ll(sx - tx * 200 + side * nx * off, sy - ty * 200 + side * ny * off)   # leave the route BEFORE the spot
                post = pr.ll(sx + tx * 200 + side * nx * off, sy + ty * 200 + side * ny * off)
                out.append(anchor(cum[i] - 200 - off) + [pre, post] + anchor(cum[i] + 200 + off)); side_pts[(off, side)].append((i, v))
    if len(spots) > 1:
        out += [[v for _, v in sorted(pts)] for pts in side_pts.values()]
    return out


def _rank_key(r):
    """Safest = walks through the fewest risk spots, then the best score, then the shortest."""
    s = r["safety"]; inc = (s.get("incidents") or {}).get("sites") or []
    return (sum(q["level"] == "high" for q in inc), sum(q["level"] == "medium" for q in inc),
            s.get("hotspots_high", 0), len(s.get("hotspots") or []), -s["score"], r["distance"])


def _gmaps_url(a, b, coords) -> str:
    """Google Maps walking directions that follow our route: up to 3 via-points along it."""
    L = path_length(coords)
    pts, acc, i = [], 0.0, 0
    targets = [L * f for f in (0.25, 0.5, 0.75)] if L > 600 else []
    for t in targets:
        while i < len(coords) - 1 and acc + haversine(coords[i], coords[i + 1]) < t:
            acc += haversine(coords[i], coords[i + 1]); i += 1
        pts.append(coords[i])
    u = (f"https://www.google.com/maps/dir/?api=1&origin={a[0]:.6f},{a[1]:.6f}"
         f"&destination={b[0]:.6f},{b[1]:.6f}&travelmode=walking")
    if pts:
        u += "&waypoints=" + quote("|".join(f"{p[0]:.6f},{p[1]:.6f}" for p in pts))
    return u


def _clean_sites(items: list) -> list:
    out = []
    for s in (items or [])[:150]:
        try:
            out.append({"id": str(s.get("id", ""))[:40], "lat": float(s["lat"]), "lng": float(s["lng"]),
                        "risk": max(0.0, min(50.0, float(s.get("risk", 0)))), "n": int(s.get("n", 1)),
                        "level": s.get("level") if s.get("level") in ("high", "medium", "low") else "low"})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _clean_audits(items: list) -> list:
    out = []
    for a in (items or [])[:400]:
        try:
            f = {k: (None if a["f"].get(k) is None else max(0.0, min(1.0, float(a["f"][k]))))
                 for k in ("light", "walk", "people", "open", "traffic")}
            out.append({"id": str(a.get("id", ""))[:40], "lat": float(a["lat"]), "lng": float(a["lng"]),
                        "safety": max(0.0, min(1.0, float(a["safety"]))), "f": f})
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return out


def _clean_obs(items: list) -> list:
    out = []
    for o in (items or [])[:300]:
        try:
            if o["factor"] in ("light", "walk") and o["value"] in (0, 1, 0.0, 1.0):
                out.append({"id": str(o.get("id", ""))[:40], "lat": float(o["lat"]), "lng": float(o["lng"]),
                            "factor": o["factor"], "value": float(o["value"])})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _ask(safest, others) -> List[dict]:
    """Decision-aware questions: unknown stretches whose answer would change which route is recommended.
    For the recommended route: would a BAD answer drop it below the runner-up?  For the runner-up: would a
    GOOD answer lift it above the recommended one?  Biggest swing first, at most 3."""
    if not others or not safest.get("safety"):
        return []
    runner = min(others, key=_rank_key)
    def key_with(r, score):
        k = list(_rank_key(r)); k[-2] = -score; return tuple(k)
    asks = []
    for u in safest["safety"].get("unknowns", []):
        if key_with(safest, u["if_bad"]) > _rank_key(runner):
            asks.append(dict(u, route_id=safest["id"], on="recommended", swing=u["if_good"] - u["if_bad"],
                             effect=f"If not, the {(runner.get('label') or 'other').lower()} route ({runner['safety']['score']}) would be safer than this one ({u['if_bad']})."))
    for u in runner["safety"].get("unknowns", []):
        if key_with(runner, u["if_good"]) < _rank_key(safest):
            tie = u["if_good"] == safest["safety"]["score"]
            asks.append(dict(u, route_id=runner["id"], on="alternative", swing=u["if_good"] - u["if_bad"],
                             effect=f"If yes, the {(runner.get('label') or 'other').lower()} route " + (
                                 f"would be just as safe ({u['if_good']}) and shorter, so we'd recommend it." if tie else
                                 f"({u['if_good']}) would beat the current pick ({safest['safety']['score']}).")))
    asks.sort(key=lambda q: -q["swing"])
    for q in asks:
        q["question"] = ASK_FACTORS[q["factor"]]
    return asks[:3]


def _quick(a, b) -> tuple:
    try:
        return sources.osrm_routes([a, b], True), "FOSSGIS OSRM (foot profile, OpenStreetMap data)"
    except sources.SourceError:
        g = graph()
        if g and g.covers(a) and g.covers(b):
            return g.routes(a, b, k=3), "Offline: cached OpenStreetMap network of central Bengaluru (approximate geometry)"
    raise HTTPException(503, "The walking-route service is unreachable. Please try again in a minute.")


@app.post("/api/route")
def route(req: RouteReq, phase: str = "full"):
    a, b = (req.origin.lat, req.origin.lng), (req.destination.lat, req.destination.lng)
    crow = haversine(a, b)
    if crow < 30:
        raise HTTPException(400, "Start and destination are the same place.")
    if crow > MAX_WALK_M:
        raise HTTPException(400, f"That is {crow/1000:.1f} km in a straight line. PedSafe plans walks up to 10 km "
                                 "from the start: choose a closer destination.")
    when = datetime.now(IST)
    if req.when:
        try:
            w = datetime.fromisoformat(req.when)
            when = w if w.tzinfo else w.replace(tzinfo=IST)
            when = when.astimezone(IST)
        except ValueError:
            raise HTTPException(400, "when must be an ISO date-time")

    sites = _clean_sites(req.incidents) if req.incidents else (demo_sites() if req.demo else [])
    audits = _clean_audits(req.audits) if req.audits else []
    obs = _clean_obs(req.observations) if req.observations else []
    if phase == "quick":                 # fast first answer: walking routes only, no scoring
        rs, router = _quick(a, b)
        rs.sort(key=lambda r: r["distance"])
        return {"phase": "quick", "routes": [{"id": i, "coords": [[round(p[0], 6), round(p[1], 6)] for p in r["coords"]],
                "distance": round(r["distance"]), "duration": round(r["distance"] / 1.3), "steps": r.get("steps", []),
                "google_maps_url": _gmaps_url(a, b, r["coords"]), "offline": bool(r.get("offline")), "safety": None,
                "label": "Fastest" if i == 0 else "Alternative", "reasons": []} for i, r in enumerate(rs[:3])],
                "provenance": {"router": router}}
    cands, router = _candidates(a, b, sites)
    lats = [p[0] for r in cands for p in r["coords"]]; lngs = [p[1] for r in cands for p in r["coords"]]
    pad = 0.003
    reports = store.active_reports(min(lats) - pad, min(lngs) - pad, max(lats) + pad, max(lngs) + pad)

    scoring_error, feat_meta = None, {}
    try:
        osm = sources.overpass_features([simplify(r["coords"], 12) for r in cands], radius_m=60)
        F = Features(osm, Proj(a[0], a[1]))
        feat_meta = {"fetched": osm.get("_fetched"), **F.counts}
    except sources.SourceError as e:
        F, scoring_error = None, f"OpenStreetMap feature service unavailable ({e}). Routes are shown without safety scores."
        if sites or audits:
            F, scoring_error = Features({"elements": []}, Proj(a[0], a[1])), "Street data unavailable: scored on demo data only."

    def make(r, i):
        item = {"id": i, "coords": [[round(p[0], 6), round(p[1], 6)] for p in r["coords"]],
                "distance": round(r["distance"]), "duration": round(r["distance"] / 1.3),   # 4.7 km/h walking
                "steps": r.get("steps", []), "google_maps_url": _gmaps_url(a, b, r["coords"]),
                "offline": bool(r.get("offline"))}
        item["safety"] = score_route(r["coords"], F, when, reports, incidents=sites or None, audits=audits or None, observations=obs or None) if F else None
        return item

    out = [make(r, i) for i, r in enumerate(cands)]
    fastest = min(out, key=lambda r: r["distance"])
    budget = max(req.max_detour, 0.5) if sites else req.max_detour
    extra_m = max(budget * fastest["distance"], 1000 if sites else 300)    # short walks: allow a fixed extra distance
    rerouted = 0
    if F and not scoring_error:
        # Go-around search: while the best route still walks through a risk spot, ask the router for routes
        # that pass beside those spots, score them, and re-rank. Up to 3 rounds.
        pr = Proj(a[0], a[1])
        attempts: Dict[tuple, int] = {}
        for _ in range(GO_ROUNDS):
            ok = [r for r in out if r["distance"] - fastest["distance"] <= extra_m] or [fastest]
            best = min(ok, key=_rank_key)
            spots = [sp for sp in _blockers(best) if attempts.get((round(sp["lat"], 4), round(sp["lng"], 4)), 0) < len(GO_AROUND)][:3]
            if not spots:
                break
            vias = []
            for sp in spots:
                k = (round(sp["lat"], 4), round(sp["lng"], 4))
                vias += _avoid_around(best["coords"], [sp], pr, GO_AROUND[attempts.get(k, 0)])
                attempts[k] = attempts.get(k, 0) + 1
            if len(spots) > 1:
                vias += _avoid_around(best["coords"], spots, pr, (250,))[-2:]   # sidestep all of them on one side
            jobs = [_pool.submit(_via_route, [a, *v, b]) for v in vias]
            new = []
            for j in jobs:
                try:
                    new += j.result()
                except Exception:
                    pass
            new = [r for r in new if r["distance"] - fastest["distance"] <= extra_m
                   and not any(overlap_ratio(r["coords"], k["coords"]) > 0.9 and overlap_ratio(k["coords"], r["coords"]) > 0.9 for k in out)]
            if not new:
                continue
            try:
                extra = sources.overpass_features([simplify(r["coords"], 12) for r in new], radius_m=60)
                seen = {(e.get("type"), e.get("id")) for e in F.raw}
                F = Features({"elements": F.raw + [e for e in extra.get("elements", []) if (e.get("type"), e.get("id")) not in seen]}, pr)
            except sources.SourceError:
                pass
            rerouted += len(new)
            for r in new:
                out.append(make(r, len(out)))
            for r in out[:-len(new)]:
                r["safety"] = score_route(r["coords"], F, when, reports, incidents=sites or None, audits=audits or None, observations=obs or None)

    for r in out:
        r["detour"] = round(r["distance"] / fastest["distance"] - 1, 3)
    if F:
        ok = [r for r in out if r["distance"] - fastest["distance"] <= extra_m] or [fastest]
        safest = min(ok, key=_rank_key)
        left = _blockers(safest)
        safest["still_passes"] = {"incidents": sum(q["kind"] == "incident" for q in left),
                                  "hotspots": sum(q["kind"] == "hotspot" for q in left)}
        rest = [r for r in out if r is not safest and r is not fastest]
        balanced = max(rest, key=lambda r: r["safety"]["score"] - 60 * r["detour"], default=None)
        if balanced and balanced["safety"]["score"] <= fastest["safety"]["score"]:
            balanced = None
        safest["label"] = "Safest" if safest is not fastest else "Safest & fastest"
        fastest.setdefault("label", "Fastest")
        if balanced:
            balanced["label"] = "Balanced"
        for r in out:
            r["reasons"] = explain(r, fastest) if r is not fastest else []
        order = [safest] + ([balanced] if balanced else []) + ([fastest] if fastest is not safest else [])
        others = [r for r in ok if r is not safest]
        if others:
            runner = min(others, key=_rank_key)
            if runner not in order:                    # show the runner-up if an answer could make it the pick
                runner.setdefault("label", "Alternative")
                runner["reasons"] = explain(runner, fastest) if runner is not fastest else []
                if _ask(safest, [runner]):
                    order.append(runner)
        safest["ask"] = _ask(safest, [r for r in order if r is not safest and r in ok])   # only routes the user can see
    else:
        fastest["label"] = "Fastest"
        order = [fastest] + [r for r in out if r is not fastest][:2]
        for r in order:
            r.setdefault("label", "Alternative"); r["reasons"] = []

    return {"routes": order, "when": when.isoformat(), "rerouted_candidates": rerouted, "night": 19 <= when.hour or when.hour < 6,
            "scoring_error": scoring_error,
            "reports_considered": len(reports),
            "provenance": {
                "router": router,
                "features": "OpenStreetMap via Overpass API" if F else None,
                "feature_counts": feat_meta,
                "reports": "Community reports from PedSafe users: unverified",
                "not_used": "No crime-incident records: Bengaluru police do not publish geocoded incident data.",
                "demo": "DEMO incidents: records from the research dataset (model detections on UCF-Crime videos) assigned to "
                        "street points near the selected trip. Simulated, not real events." if sites else None,
            }}


# ------------------------------------------------------------------------------------------ hotspots
def _when(s: Optional[str]) -> datetime:
    if not s:
        return datetime.now(IST)
    try:
        w = datetime.fromisoformat(s)
    except ValueError:
        raise HTTPException(400, "when must be an ISO date-time")
    return (w if w.tzinfo else w.replace(tzinfo=IST)).astimezone(IST)


@app.get("/api/hotspots")
def risk_hotspots(s: float, w: float, n: float, e: float, when: Optional[str] = None):
    """Evidence-only risk hotspots + safety points (police, hospitals, CCTV, lamps) for the visible map."""
    if (n - s) > 0.035 or (e - w) > 0.035:
        return {"zoom_in": True, "hotspots": [], "points": []}
    t = _when(when)
    tiles = [(ty, tx) for ty in range(int(math.floor(s / sources.TILE)), int(math.floor(n / sources.TILE)) + 1)
             for tx in range(int(math.floor(w / sources.TILE)), int(math.floor(e / sources.TILE)) + 1)]
    elements, failed = [], 0
    for res in _pool.map(lambda k: _safe_tile(*k), tiles):
        if res is None:
            failed += 1
        else:
            elements += res.get("elements", [])
    if failed == len(tiles):
        raise HTTPException(503, "OpenStreetMap feature service is unavailable right now.")
    F = Features({"elements": elements}, Proj((s + n) / 2, (w + e) / 2))
    reps = store.active_reports(s, w, n, e)
    pts = [p for p in F.points if s <= p["lat"] <= n and w <= p["lng"] <= e]
    return {"hotspots": hotspots(F, (s, w, n, e), t, reps), "points": pts[:1500], "night": 19 <= t.hour or t.hour < 6,
            "factors": FACTORS, "incomplete": failed > 0,
            "source": "OpenStreetMap contributors (Overpass API). Environment evidence, not crime records."}


class AreaReq(BaseModel):
    lat: float
    lng: float
    when: Optional[str] = None
    radius: float = Field(300, ge=100, le=600)
    incidents: Optional[List[dict]] = None
    audits: Optional[List[dict]] = None
    observations: Optional[List[dict]] = None


@app.post("/api/area")
def area(req: AreaReq):
    """Safety score of the streets within `radius` of a place (the dashboard's area score)."""
    t = _when(req.when)
    d = req.radius / 111000.0; dl = d / max(0.2, math.cos(math.radians(req.lat)))
    s, n, w, e = req.lat - d, req.lat + d, req.lng - dl, req.lng + dl
    tiles = [(ty, tx) for ty in range(int(math.floor(s / sources.TILE)), int(math.floor(n / sources.TILE)) + 1)
             for tx in range(int(math.floor(w / sources.TILE)), int(math.floor(e / sources.TILE)) + 1)]
    elements = []
    res = list(_pool.map(lambda k: _safe_tile(*k), tiles))
    if all(r is None for r in res):
        raise HTTPException(503, "OpenStreetMap feature service is unavailable right now.")
    for r in res:
        if r is not None:
            elements += r.get("elements", [])
    F = Features({"elements": elements}, Proj(req.lat, req.lng))
    out = area_score(F, (req.lat, req.lng), t, store.active_reports(s, w, n, e), req.radius,
                     incidents=_clean_sites(req.incidents) or None, audits=_clean_audits(req.audits) or None,
                     observations=_clean_obs(req.observations) or None)
    if out is None:
        raise HTTPException(404, "No mapped streets near this place.")
    return {**out, "incomplete": any(r is None for r in res)}


@app.get("/api/streets")
def streets(lat: float, lng: float, r: int = Query(1000, ge=200, le=1500)):
    """Walkable street points around a place (used to assign demo incidents to real streets)."""
    dlat = r / 111000; dlng = r / (111000 * max(0.2, math.cos(math.radians(lat))))
    tiles = [(ty, tx) for ty in range(int(math.floor((lat - dlat) / sources.TILE)), int(math.floor((lat + dlat) / sources.TILE)) + 1)
             for tx in range(int(math.floor((lng - dlng) / sources.TILE)), int(math.floor((lng + dlng) / sources.TILE)) + 1)]
    pts, seen = [], set()
    for res in _pool.map(lambda k: _safe_tile(*k), tiles):
        for e in (res or {}).get("elements", []):
            hw = (e.get("tags") or {}).get("highway")
            if e.get("type") != "way" or not hw or hw in ("motorway", "motorway_link", "trunk", "trunk_link", "construction", "proposed"):
                continue
            for p in e.get("geometry", []):
                if haversine((lat, lng), (p["lat"], p["lon"])) <= r:
                    k = (round(p["lat"], 4), round(p["lon"], 4))
                    if k not in seen:
                        seen.add(k); pts.append([round(p["lat"], 6), round(p["lon"], 6)])
    if not pts:
        raise HTTPException(503, "Street data for this place is unavailable right now.")
    return {"points": pts[:3000]}


def _safe_tile(ty, tx):
    try:
        return sources.overpass_tile(ty, tx)
    except sources.SourceError:
        return None


# ------------------------------------------------------------------------------------------ help
@app.get("/api/help")
def help_nearby(lat: float, lng: float, radius: int = Query(2000, ge=200, le=5000)):
    try:
        items = sources.nearby_help(lat, lng, radius)
    except sources.SourceError as e:
        return {"items": [], "error": f"Could not reach OpenStreetMap ({e}). Use the helplines.", "helplines": HELPLINES}
    for it in items:
        it["distance"] = round(haversine((lat, lng), (it["lat"], it["lng"])))
    items.sort(key=lambda x: ({"police": 0, "hospital": 1, "clinic": 2, "pharmacy": 3, "fuel": 4}.get(x["kind"], 9), x["distance"]))
    return {"items": items[:40], "helplines": HELPLINES, "source": "OpenStreetMap contributors (Overpass API)"}


# ------------------------------------------------------------------------------------------ reports
class ReportIn(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    category: str
    note: str = ""


@app.get("/api/reports")
def reports(s: float, w: float, n: float, e: float):
    if (n - s) > 0.6 or (e - w) > 0.6:
        return {"reports": [], "note": "zoom in to see reports"}
    return {"reports": store.active_reports(s, w, n, e)}


@app.post("/api/reports")
def add_report(r: ReportIn, request: Request):
    try:
        return store.add_report(r.lat, r.lng, r.category, r.note, request.client.host if request.client else "?")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except PermissionError as e:
        raise HTTPException(429, str(e))


@app.post("/api/reports/{rid}/{kind}")
def vote(rid: int, kind: str, request: Request):
    try:
        return store.vote(rid, kind, request.client.host if request.client else "?")
    except KeyError:
        raise HTTPException(404, "report not found")
    except ValueError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------------------------------ live share
class ShareNew(BaseModel):
    name: str = ""


class ShareUpd(BaseModel):
    token: str
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)
    acc: float = 0
    status: str = "walking"
    dest: Optional[dict] = None


@app.post("/api/share")
def share_new(s: ShareNew):
    return store.new_share(s.name)


@app.post("/api/share/{sid}")
def share_update(sid: str, u: ShareUpd):
    try:
        return store.update_share(sid, u.token, u.lat, u.lng, u.acc, u.status, u.dest)
    except PermissionError as e:
        raise HTTPException(403, str(e))


@app.get("/api/share/{sid}")
def share_read(sid: str):
    try:
        return store.read_share(sid)
    except KeyError:
        raise HTTPException(404, "This live location link has expired or does not exist.")
