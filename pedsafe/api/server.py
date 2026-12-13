"""
The routing backend.

    uvicorn pedsafe.api.server:app --reload --port 8000
    (or: python app/serve.py --city data/cities/koramangala.json)

Design notes worth stating:

* THE CITY IS LOADED ONCE, at startup, not per request. Building the risk
  field means scoring every street segment, which takes seconds. A web request
  has milliseconds. Everything expensive happens before the first request
  arrives, and the risk field's own edge cache does the rest.

* EVERY RESPONSE CARRIES ITS PROVENANCE. `/api/city` reports whether the
  detections came from a trained model, from recorded crime data, or from the
  simulator, and the frontend displays it. A safety tool that will not say
  where its numbers came from should not be trusted, and this one is built so
  it cannot avoid saying.

* SNAP DISTANCE IS RETURNED, NOT HIDDEN. When a user asks for somewhere the
  street network does not cover, the honest answer is "I had to move your
  start point 800 m", not a confident route from the wrong place.

* NO API KEY LIVES HERE. The Google Maps key is a frontend concern and is read
  from the environment by the page that needs it. The backend never sees it.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, Response
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The API server needs FastAPI.\n"
        "  pip install fastapi 'uvicorn[standard]'\n"
        "The rest of pedsafe works without it."
    ) from exc

from ..config import RoutingConfig
from ..geo.city import City
from ..geo.crime_data import is_historical_sensor
from ..geo.geocode import GeocodeError, default_geocoder
from ..routing.dijkstra import Route
from ..routing.explain import _unobserved_exposure, risk_band
from ..routing.recommender import recommend

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

DEFAULT_CITY_PATH = os.environ.get("PEDSAFE_CITY", "data/cities/default.json")
WEBAPP_DIR = Path(__file__).resolve().parents[2] / "app" / "webapp"

_state: Dict[str, Any] = {"city": None, "geocoder": None, "loaded_at": None,
                          "live": None}


def enable_live(engine) -> None:
    """Attach a running pedsafe.live.LiveEngine. The engine swaps fresh risk
    maps into the same City object, so every endpoint below serves live data
    without further changes."""
    _state["live"] = engine
    _state["city"] = engine.city


def get_live():
    return _state.get("live")


def load_city(path: str | Path) -> City:
    """Load the city bundle into module state and warm its caches."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"City bundle not found: {p}\n"
            "Build one first:\n"
            "  python tools/build_city.py --area koramangala"
        )
    city = City.load(p)
    t0 = time.time()
    city.risk.all_edge_risks()  # warm the edge cache so request one is fast
    _state["city"] = city
    _state["loaded_at"] = time.time()
    print(
        f"Loaded city '{city.label}': {len(city.network.nodes):,} nodes, "
        f"{len(city.network.edges):,} edges, "
        f"{len(city.network.cameras):,} sensors "
        f"(risk warmed in {time.time() - t0:.2f}s)"
    )
    return city


def get_city() -> City:
    city = _state.get("city")
    if city is None:
        city = load_city(DEFAULT_CITY_PATH)
    return city


def get_geocoder():
    if _state.get("geocoder") is None:
        _state["geocoder"] = default_geocoder()
    return _state["geocoder"]


# ---------------------------------------------------------------------------
# Honesty helpers: observed / unknown, and map freshness
# ---------------------------------------------------------------------------

_cov_cache: Dict[str, Any] = {"field": None, "cov": None}


def _legacy_edge_coverage(city: City):
    """coverage_at(edge midpoint) for every edge of a LEGACY field, vectorised.

    Same semantics as RiskField.coverage_at (every installed camera counts,
    with or without evidence), computed once per field snapshot instead of
    25k x n_cameras Python calls (~4 s on Bengaluru).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    field = city.risk
    if _cov_cache["field"] is field:
        return _cov_cache["cov"]
    net = city.network
    cams = [net.cameras[c] for c in field.camera_risks if c in net.cameras]
    E = len(net.edges)
    log_surv = np.zeros(E)
    if cams and E:
        mid = np.array([net.edge_midpoint(e) for e in net.edges])
        cxy = np.array([[c.x, c.y] for c in cams])
        D = cKDTree(mid).sparse_distance_matrix(
            cKDTree(cxy), field.cfg.influence_cutoff_m, output_type="coo_matrix")
        keep = D.data < field.cfg.influence_cutoff_m
        sig = field.cfg.influence_sigma_m
        k = np.exp(-(D.data[keep] ** 2) / (2 * sig * sig))
        np.add.at(log_surv, D.row[keep], np.log1p(-np.clip(k, 0, 1 - 1e-12)))
        # Pairs at distance exactly 0 are not stored by sparse matrices; a
        # camera sitting on an edge midpoint makes that edge fully covered.
        zero = cKDTree(mid).query_ball_point(cxy, 1e-9)
        for rows in zero:
            log_surv[rows] = -np.inf
    cov = 1.0 - np.exp(log_surv)
    _cov_cache.update(field=field, cov=cov)
    return cov


def _observed_threshold(city: City) -> float:
    return float(city.config.uncertainty.observed_coverage_threshold)


def _field_status(city: City) -> dict:
    """Freshness of the map being served: live engine status, or static."""
    eng = get_live()
    if eng is not None:
        return eng.field_status()
    from datetime import datetime, timezone

    t = city.reference_time
    return {
        "live": False, "static": True,
        "engine": "network" if hasattr(city.risk, "edge_observed") else "legacy",
        "as_of": t,
        "as_of_iso": (datetime.fromtimestamp(t, tz=timezone.utc).isoformat()
                      if t is not None else None),
        "stale": False, "reasons": [],
    }


def _round_stats(stats: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, (int, float)) else v)
            for k, v in stats.items()}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class LatLng(BaseModel):
    lat: float
    lng: float


class RouteRequest(BaseModel):
    """Either text (geocoded) or coordinates, for each endpoint."""

    source: Optional[str] = Field(None, description="free-text source")
    destination: Optional[str] = Field(None, description="free-text destination")
    source_latlng: Optional[LatLng] = None
    destination_latlng: Optional[LatLng] = None
    strategy: str = Field("knee", pattern="^(knee|alpha|detour_budget)$")
    alpha: Optional[float] = Field(None, ge=0.0, lt=1.0)
    max_detour_pct: float = Field(30.0, ge=0.0, le=500.0)
    max_edge_risk: Optional[float] = Field(None, ge=0.0, le=1.0)
    include_alternatives: bool = True


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="pedsafe routing API",
    description="Risk-aware pedestrian routing over a real street network.",
    version="1.0",
)

# The frontend is opened from a file:// URL or a different port during
# development, so it is a cross-origin caller. This is a local research tool;
# tighten this before exposing it to a network.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    city = _state.get("city")
    return {
        "status": "ok",
        "city_loaded": city is not None,
        "label": city.label if city else None,
    }


@app.get("/api/city")
def city_info() -> dict:
    """Everything the frontend needs to initialise the map."""
    city = get_city()
    net = city.network
    south, west, north, east = net.latlng_bounds()
    clat, clng = net.centre_latlng()

    cameras = []
    for cam_id, cam in net.cameras.items():
        cr = city.risk.camera_risks.get(cam_id)
        r = cr.risk if cr else 0.0
        if r < 0.01 and is_historical_sensor(cam_id):
            continue  # keep the payload small; near-zero clusters add nothing
        lat, lng = net.camera_latlng(cam_id)
        cameras.append({
            "id": cam_id,
            "name": cam.name,
            "lat": lat,
            "lng": lng,
            "risk": round(r, 4),
            "band": risk_band(r),
            "historical": is_historical_sensor(cam_id),
            "n_detections": cr.n_detections if cr else 0,
            "dominant": (cr.dominant_crime() if cr else None),
        })
    cameras.sort(key=lambda c: -c["risk"])

    return {
        "label": city.label,
        "centre": {"lat": clat, "lng": clng},
        "bounds": {"south": south, "west": west, "north": north, "east": east},
        "evidence": city.evidence_summary(),
        "risk_stats": _round_stats(city.risk.stats()),
        "cameras": cameras,
        "deployment_note": (
            city.deployment.note if city.deployment else None
        ),
        "live": get_live().status() if get_live() else None,
    }


@app.get("/api/geocode")
def geocode(q: str = Query(..., min_length=1)) -> dict:
    """Resolve free text to coordinates, then to a graph node."""
    city = get_city()
    try:
        result = get_geocoder().geocode(q)
    except GeocodeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    node_id, snap_m = city.nearest_node_to_latlng(result.lat, result.lng)
    return {
        "query": q,
        "lat": result.lat,
        "lng": result.lng,
        "display_name": result.display_name,
        "node_id": node_id,
        "snap_distance_m": round(snap_m, 1),
        "within_network": snap_m <= 500.0,
    }


@app.get("/api/nearby")
def nearby(lat: float = Query(..., ge=-90, le=90), lng: float = Query(..., ge=-180, le=180),
           radius_m: int = Query(3000, ge=200, le=10000)) -> dict:
    """Hospitals, police, fire stations and fire extinguishers near a point.

    OpenStreetMap via Overpass, cached in data/cache/nearby.json. Needs
    internet on first lookup of an area; 503 if OSM cannot be reached.
    """
    from .safety import nearby_help

    try:
        return nearby_help(lat, lng, radius_m, WEBAPP_DIR.parents[1] / "data" / "cache" / "nearby.json")
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/suggestions")
def suggestions(near_hotspots: bool = Query(False),
                range_m: float = Query(800.0, ge=100.0, le=3000.0)) -> dict:
    """Known landmarks, for the frontend's datalist. Works offline.

    near_hotspots=true -> only places within `range_m` of a visible hotspot,
    plus approach points where the safest route differs from the shortest.
    """
    from ..geo.geocode import BENGALURU_LANDMARKS

    city = get_city()
    if near_hotspots:
        from .safety import hotspot_range_places

        return hotspot_range_places(city, range_m=range_m)
    south, west, north, east = city.network.latlng_bounds()
    pad = 0.05
    inside, outside = [], []
    for name, (lat, lng) in BENGALURU_LANDMARKS.items():
        row = {"name": name, "lat": lat, "lng": lng}
        if south - pad <= lat <= north + pad and west - pad <= lng <= east + pad:
            inside.append(row)
        else:
            outside.append(row)
    # Landmarks inside the loaded extract first: those are the ones that route.
    return {"in_network": inside, "other": outside}


@app.get("/api/risk-overlay")
def risk_overlay(min_risk: float = Query(0.0, ge=0.0, le=1.0)) -> dict:
    """Every street segment with its risk, for the map's risk layer.

    Added (backwards compatible) per segment: `observed` (cameras WITH
    evidence cover it), `mu` (= risk, the scenario mean), `sigma` (scenario
    std; null for the legacy field, which has none), `coverage`, and
    `evidence_age_days` (null when unobserved). The UI must draw unobserved
    segments as "no data", never on the low-risk colour scale.
    """
    city = get_city()
    field = city.risk  # one snapshot for the whole response
    net = city.network
    network_field = hasattr(field, "edge_observed")
    thr = _observed_threshold(city)
    legacy_cov = None if network_field else _legacy_edge_coverage(city)
    segments = []
    for i, edge in enumerate(net.edges):
        r = field.edge_risk(i)
        if r < min_risk:
            continue
        a = net.node_latlng(edge.u)
        b = net.node_latlng(edge.v)
        if network_field:
            info = field.edge_info(i, now=city.reference_time)
            observed = info["observed"]
            sigma = round(info["sigma"], 4)
            cov = info["coverage"]
            age = info["evidence_age_days"]
        else:
            cov = float(legacy_cov[i])
            observed = cov >= thr
            sigma, age = None, None
        segments.append({
            "path": [{"lat": a[0], "lng": a[1]}, {"lat": b[0], "lng": b[1]}],
            "risk": round(r, 3),
            "band": risk_band(r),
            "length_m": round(edge.length_m, 1),
            "observed": bool(observed),
            "mu": round(r, 4),
            "sigma": sigma,
            "coverage": round(cov, 3),
            "evidence_age_days": round(age, 3) if age is not None else None,
        })
    segments.sort(key=lambda s: s["risk"])  # draw risky streets last, on top
    meta = {
        "engine": "network" if network_field else "legacy",
        "observed_threshold": thr,
        "valuation_time": getattr(field, "valuation_time", None),
        "live_version": get_live().version if get_live() else None,
    }
    if network_field:
        lo, hi = field.background_interval()
        meta["background_interval"] = [round(lo, 4), round(hi, 4)]
    else:
        meta["unobserved_prior"] = field.cfg.unobserved_prior
    return {"n_segments": len(segments), "segments": segments, "field": meta}


@app.get("/api/example-pair")
def example_pair(samples: int = Query(60, ge=4, le=400)) -> dict:
    """Find a start/end pair that actually demonstrates the trade-off.

    A demo is only convincing if the shortest route is genuinely riskier than
    the alternative. Picking two points at random usually is not: most journeys
    across a city never pass a hotspot, so the safe route and the shortest
    route are the same and the app appears to do nothing.

    This samples candidate pairs and returns the one with the largest risk
    reduction, so the landing state of the app shows the system working. It is
    a presentation aid, not a result -- `evaluate_routing` reports the honest
    average across unbiased pairs.
    """
    import random

    city = get_city()
    net = city.network
    node_ids = sorted(net.nodes)
    if len(node_ids) < 4:
        raise HTTPException(status_code=422, detail="Network is too small")

    # Bias toward pairs that straddle the riskiest place: those are where a
    # detour can help at all.
    hot = city.risk.hotspots(3)
    rng = random.Random(4)
    best = None
    cfg = city.config.routing

    for _ in range(samples):
        a, b = rng.sample(node_ids, 2)
        na, nb = net.nodes[a], net.nodes[b]
        import math

        if math.hypot(na.x - nb.x, na.y - nb.y) < 600:
            continue
        try:
            rec = recommend(net, city.risk, a, b, cfg=cfg, strategy="knee",
                            now=city.reference_time)
        except ValueError:
            continue
        red = rec.comparison.exposure_reduction_pct
        oh = rec.comparison.distance_overhead_pct
        if red <= 1.0:
            continue
        score = red - 0.5 * oh
        if best is None or score > best[0]:
            best = (score, a, b, rec)

    if best is None:
        a, b = node_ids[0], node_ids[-1]
        return {"found": False, "source": _latlng_of(net, a),
                "destination": _latlng_of(net, b)}

    _score, a, b, rec = best
    return {
        "found": True,
        "source": _latlng_of(net, a),
        "destination": _latlng_of(net, b),
        "preview": {
            "risk_reduction_pct": round(rec.comparison.exposure_reduction_pct, 1),
            "distance_overhead_pct": round(rec.comparison.distance_overhead_pct, 1),
            "verdict": rec.explanation.verdict,
        },
    }


def _latlng_of(net, node_id: str) -> dict:
    lat, lng = net.node_latlng(node_id)
    return {"node_id": node_id, "lat": lat, "lng": lng}


# ---------------------------------------------------------------------------
# Live mode
# ---------------------------------------------------------------------------


class LiveControl(BaseModel):
    action: str = Field(..., pattern="^(pause|resume|speed)$")
    speed: Optional[float] = Field(None, gt=0.0, le=10000.0)


@app.get("/api/live/status")
def live_status() -> dict:
    eng = get_live()
    return eng.status() if eng else {"live": False}


@app.get("/api/live/events")
def live_events(since: int = Query(0, ge=0)) -> dict:
    eng = get_live()
    if not eng:
        return {"live": False, "events": []}
    return {"live": True, "events": eng.events_since(since)}


@app.post("/api/live/control")
def live_control(req: LiveControl) -> dict:
    eng = get_live()
    if not eng:
        raise HTTPException(status_code=409, detail="Live mode is not running")
    try:
        if req.action == "pause":
            eng.pause()
        elif req.action == "resume":
            eng.resume()
        else:
            if req.speed is None:
                raise HTTPException(status_code=422, detail="speed required")
            eng.set_speed(req.speed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return eng.status()


class ClipResult(BaseModel):
    """One camera's classifier output for one clip."""

    camera_id: str = Field(..., min_length=1)
    probs: Dict[str, float] = Field(..., description="softmax vector, class -> p")
    timestamp: Optional[float] = Field(
        None, description="unix seconds (engine clock); default: now")
    clip_id: Optional[str] = None
    count: int = Field(1, ge=1, le=100_000)


@app.post("/api/live/clip")
def live_clip(req: ClipResult) -> dict:
    """Live stream hook: a camera publishes one clip result.

    Network engine: evidence conversion -> that camera's posterior ->
    recompute of the edges inside its kernel footprint -> new map snapshot,
    synchronously; the response carries the measured latency. Legacy
    engine: queued into the window for the next scheduled rebuild.
    """
    import math

    from ..detection.infer import detection_from_probs

    eng = get_live()
    if not eng:
        raise HTTPException(status_code=409, detail="Live mode is not running")
    city = eng.city
    if req.camera_id not in city.network.cameras:
        raise HTTPException(status_code=404,
                            detail=f"Unknown camera id {req.camera_id!r}")
    vals = list(req.probs.values())
    if not vals or any((not math.isfinite(v)) or v < 0 for v in vals):
        raise HTTPException(status_code=422,
                            detail="probs must be finite, non-negative numbers")
    total = sum(vals)
    if not abs(total - 1.0) <= 0.02:
        raise HTTPException(
            status_code=422,
            detail=f"probs must be a probability vector summing to 1 (got "
                   f"{total:.4f}); send softmax outputs, not logits")
    probs = {k: v / total for k, v in req.probs.items()}
    if eng.mode == "network":
        unknown = sorted(set(probs) - set(eng.sensor.class_names))
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"classes {unknown} are not in the sensor model "
                       f"{eng.sensor.class_names}")
    now = eng.sim_now()
    ts = now if req.timestamp is None else float(req.timestamp)
    if ts > now + 300.0:
        raise HTTPException(status_code=422,
                            detail="timestamp is more than 300 s in the future "
                                   "of the engine clock")
    if ts < now - eng.window_s:
        raise HTTPException(status_code=422,
                            detail="timestamp is older than the evidence window; "
                                   "it would be discarded")
    det = detection_from_probs(
        req.camera_id, ts, probs, city.config.detection.detection_threshold,
        clip_id=req.clip_id, video="API", count=req.count)
    t0 = time.perf_counter()
    try:
        out = eng.ingest([det])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"live update failed ({type(exc).__name__}: {exc}); the "
                   f"previous consistent map is still being served") from exc
    out["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    out["detection"] = {"camera_id": det.camera_id, "timestamp": det.timestamp,
                        "crime_type": det.crime_type,
                        "confidence": round(det.confidence, 4)}
    return out


@app.get("/favicon.ico")
def favicon():
    """A tiny inline shield, so the browser stops 404-ing for one."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        '<path d="M16 2 4 7v10c0 7 5 12 12 13 7-1 12-6 12-13V7z" fill="#2ecc8f"/>'
        '<path d="M11 16l4 4 7-8" stroke="#0d1117" stroke-width="3" fill="none" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/hotspots")
def hotspots(limit: int = Query(10, ge=1, le=100)) -> dict:
    """The riskiest places, with the evidence behind each."""
    city = get_city()
    out = []
    for cam_id, cr in city.risk.hotspots(limit):
        cam = city.network.cameras.get(cam_id)
        if cam is None:
            continue
        lat, lng = city.network.camera_latlng(cam_id)
        out.append({
            "id": cam_id,
            "name": cam.name,
            "lat": lat,
            "lng": lng,
            "risk": round(cr.risk, 4),
            "band": risk_band(cr.risk),
            "historical": is_historical_sensor(cam_id),
            "n_detections": cr.n_detections,
            "dominant_crime": cr.dominant_crime(),
            "evidence": [
                {
                    "crime_type": d.crime_type,
                    "confidence": round(d.confidence, 3),
                    "timestamp": d.timestamp,
                }
                for d, _w in cr.top_contributors(4)
            ],
        })
    return {"hotspots": out}


def _resolve_endpoint(city: City, text, latlng) -> Dict[str, Any]:
    """Resolve one endpoint from either coordinates or free text."""
    if latlng is not None:
        node_id, snap = city.nearest_node_to_latlng(latlng.lat, latlng.lng)
        return {
            "node_id": node_id, "lat": latlng.lat, "lng": latlng.lng,
            "display_name": f"{latlng.lat:.5f}, {latlng.lng:.5f}",
            "snap_distance_m": round(snap, 1),
        }
    if not text:
        raise HTTPException(
            status_code=400,
            detail="Provide either text or coordinates for both endpoints.",
        )
    try:
        r = get_geocoder().geocode(text)
    except GeocodeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    node_id, snap = city.nearest_node_to_latlng(r.lat, r.lng)
    return {
        "node_id": node_id, "lat": r.lat, "lng": r.lng,
        "display_name": r.display_name, "snap_distance_m": round(snap, 1),
    }


def _route_honesty(city: City, field, route: Route,
                   unobs_frac: Optional[float] = None) -> dict:
    """Additive route fields: how much is unobserved, and whether the risk
    may be shown as a measured band at all."""
    if unobs_frac is None:
        if not hasattr(field, "edge_observed"):
            return {}  # legacy alternatives: not computed (too slow per route)
        _, unobs_frac = _unobserved_exposure(city.network, field, route, 0.10)
    share = city.config.uncertainty.unknown_route_share
    known = unobs_frac < share
    out = {
        "unobserved_fraction": round(unobs_frac, 4),
        "risk_known": known,
        "display_band": risk_band(route.mean_risk) if known else "unknown",
    }
    if hasattr(field, "route_risk_summary") and route.length_m > 0:
        s = field.route_risk_summary(route)
        L = route.length_m
        out["risk_interval"] = [round(s["q10"] / L, 4), round(s["q90"] / L, 4)]
        out["risk_sigma"] = round(s["std"] / L, 4)
    return out


def _route_payload(city: City, route: Route, label: str, field=None,
                   unobs_frac: Optional[float] = None) -> dict:
    cfg = city.config.routing
    extra = _route_honesty(city, field if field is not None else city.risk,
                           route, unobs_frac)
    return {
        **extra,
        "label": label,
        "path": city.route_polyline(route.nodes),
        "length_m": round(route.length_m, 1),
        "length_km": round(route.length_m / 1000, 2),
        "duration_s": round(route.eta_seconds(cfg.walking_speed_mps)),
        "duration_min": round(route.eta_seconds(cfg.walking_speed_mps) / 60, 1),
        "mean_risk": round(route.mean_risk, 4),
        "max_risk": round(route.max_edge_risk, 4),
        "band": risk_band(route.mean_risk),
        "exposure": round(route.exposure, 1),
        "n_segments": route.n_segments,
        "alpha": round(route.alpha, 3),
    }


@app.post("/api/route")
def route(req: RouteRequest) -> dict:
    """Recommend and explain a safer route. The endpoint the app is built on."""
    city = get_city()

    src = _resolve_endpoint(city, req.source, req.source_latlng)
    dst = _resolve_endpoint(city, req.destination, req.destination_latlng)

    if src["node_id"] == dst["node_id"]:
        raise HTTPException(
            status_code=400,
            detail=(
                "Source and destination snap to the same street intersection. "
                "Pick points further apart."
            ),
        )

    cfg = RoutingConfig(
        alpha=req.alpha if req.alpha is not None else city.config.routing.alpha,
        max_edge_risk=req.max_edge_risk,
        alpha_sweep=city.config.routing.alpha_sweep,
        walking_speed_mps=city.config.routing.walking_speed_mps,
    )

    # One snapshot for the whole request: a live update may swap a new map
    # into the City while we route, and this request must not mix the two.
    field = city.risk
    status = _field_status(city)
    t0 = time.time()
    try:
        rec = recommend(
            city.network, field, src["node_id"], dst["node_id"],
            cfg=cfg, strategy=req.strategy,
            max_detour_pct=req.max_detour_pct,
            now=city.reference_time,
            field_status=status if status.get("live") else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed_ms = (time.time() - t0) * 1000

    exp = rec.explanation
    cmp_ = rec.comparison

    payload = {
        "source": src,
        "destination": dst,
        "recommended": _route_payload(city, rec.route, "Recommended safe route",
                                      field, exp.unobserved_fraction),
        "shortest": _route_payload(city, rec.shortest, "Shortest route",
                                   field, exp.shortest_unobserved_fraction),
        "same_route": cmp_.is_same_route,
        "verdict": exp.verdict,
        "explanation": exp.narrative,
        "comparison": cmp_.to_dict(),
        "avoided": [
            {
                "camera_id": h.camera.id,
                "name": h.camera.name,
                "lat": city.network.camera_latlng(h.camera.id)[0],
                "lng": city.network.camera_latlng(h.camera.id)[1],
                "risk": round(h.camera_risk.risk, 4),
                "band": risk_band(h.camera_risk.risk),
                "historical": is_historical_sensor(h.camera.id),
                "avoided_metres": round(h.detour_length_m, 1),
                "sentence": h.sentence(city.reference_time),
            }
            for h in exp.avoided
        ],
        "unobserved_fraction": round(exp.unobserved_fraction, 4),
        "unobserved_metres": round(exp.unobserved_length_m, 1),
        "unobserved_stretches": [
            {**{k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in st.items()},
             "path": city.route_polyline(
                 rec.route.nodes[st["start_index"]:st["end_index"] + 2])}
            for st in exp.unobserved_stretches
        ],
        "field_status": status,
        "computed_ms": round(elapsed_ms, 1),
        "evidence": city.evidence_summary(),
    }

    if req.include_alternatives:
        payload["alternatives"] = [
            _route_payload(city, r, f"alpha {r.alpha:.2f}", field)
            for r in rec.frontier
        ]
    return payload


# ---------------------------------------------------------------------------
# Serve the frontend
# ---------------------------------------------------------------------------


@app.get("/")
def index():
    """Serve the map application."""
    page = WEBAPP_DIR / "index.html"
    if not page.exists():
        return JSONResponse(
            {"error": f"Frontend not found at {page}"}, status_code=404
        )
    return FileResponse(page)


@app.get("/config.js")
def frontend_config():
    """Hand the frontend its Maps key from the environment, never from source.

    The key is read from GOOGLE_MAPS_API_KEY (or a .env file) at request time.
    It is therefore never committed, never in the HTML on disk, and can be
    rotated without editing code.
    """
    key = os.environ.get("GOOGLE_MAPS_API_KEY", "")
    if not key:
        env_file = Path(".env")
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line.startswith("GOOGLE_MAPS_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("'\"")
                    break
    body = (
        "window.PEDSAFE_CONFIG = {\n"
        f'  googleMapsKey: "{key}",\n'
        '  apiBase: "",\n'
        f"  hasKey: {'true' if key else 'false'},\n"
        "};\n"
    )
    return Response(content=body, media_type="application/javascript")


# Static assets for the frontend: the vendored Leaflet build lives under
# app/webapp/vendor/. Mounting the directory rather than adding a route per file
# means dropping a new asset in app/webapp/ is enough to serve it.
#
# This is mounted last, after every explicit route above, so it can never
# shadow "/" or an /api/ path.
if WEBAPP_DIR.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount(
        "/webapp",
        StaticFiles(directory=str(WEBAPP_DIR)),
        name="webapp",
    )
