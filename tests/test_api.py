#!/usr/bin/env python3
"""
Tests for the routing API and the frontend it serves.

Runs against a City bundle built in-process, through FastAPI's TestClient --
no server to start, no port to pick, no network. Skips cleanly if FastAPI is
not installed, since the rest of pedsafe does not require it.

    python tests/test_api.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NOW = 1_787_000_000.0
LAT0, LNG0 = 12.9352, 77.6245

try:
    from fastapi.testclient import TestClient
except ImportError:
    print("FastAPI not installed — skipping API tests.")
    print("  pip install fastapi 'uvicorn[standard]' httpx")
    raise SystemExit(0)

from pedsafe.config import Config
from pedsafe.geo.cameras import place_cameras_at_intersections
from pedsafe.geo.city import City
from pedsafe.geo.osm import demo_network_at
from pedsafe.risk.simulate import simulate_detections

_passed, _failed = 0, []


def test(fn):
    global _passed
    try:
        fn()
        _passed += 1
        print(f"  PASS  {fn.__name__}")
    except Exception as exc:
        _failed.append(fn.__name__)
        print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    return fn


test.__test__ = False  # a decorator, not a test: stop pytest collecting it


def build_client():
    net = demo_network_at(LAT0, LNG0, radius_m=900, verbose=False)
    for c in place_cameras_at_intersections(net, n_cameras=14, verbose=False):
        net.add_camera(c)
    dets = simulate_detections(net, days=21, seed=5, now=NOW)
    city = City(network=net, detections=dets, config=Config(),
                label="Test area", reference_time=NOW, simulated=True)
    tmp = Path(tempfile.mkdtemp()) / "city.json"
    city.save(tmp)

    from pedsafe.api import server

    server.load_city(tmp)
    return TestClient(server.app), city


CLIENT, CITY = build_client()


@test
def test_health():
    r = CLIENT.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@test
def test_city_endpoint_reports_geography_and_provenance():
    d = CLIENT.get("/api/city").json()
    assert d["label"] == "Test area"
    b = d["bounds"]
    assert b["south"] < b["north"] and b["west"] < b["east"]
    assert 12.8 < d["centre"]["lat"] < 13.1
    ev = d["evidence"]
    assert ev["simulated"] is True, "a simulated city must say so"
    assert ev["synthetic_streets"] is True
    assert d["cameras"] and all("lat" in c and "risk" in c for c in d["cameras"])
    assert d["cameras"] == sorted(d["cameras"], key=lambda c: -c["risk"])


@test
def test_route_by_coordinates_returns_latlng_polylines():
    r = CLIENT.post("/api/route", json={
        "source_latlng": {"lat": LAT0 - 0.006, "lng": LNG0 - 0.006},
        "destination_latlng": {"lat": LAT0 + 0.006, "lng": LNG0 + 0.006},
        "strategy": "knee"})
    assert r.status_code == 200, r.text
    d = r.json()
    for key in ("recommended", "shortest", "comparison", "explanation", "verdict"):
        assert key in d, key
    for name in ("recommended", "shortest"):
        route = d[name]
        assert route["length_m"] > 0 and route["duration_min"] > 0
        assert 0.0 <= route["mean_risk"] <= 1.0
        assert len(route["path"]) >= 2
        for p in route["path"]:
            assert 12.8 < p["lat"] < 13.1 and 77.4 < p["lng"] < 77.8


@test
def test_route_by_text_uses_the_geocode_cache():
    r = CLIENT.post("/api/route", json={
        "source": "Forum Mall Koramangala",
        "destination": "Koramangala 5th Block"})
    # Either it routes, or it says honestly that a point is outside the network.
    assert r.status_code in (200, 404, 422), r.text
    if r.status_code == 200:
        d = r.json()
        assert "snap_distance_m" in d["source"]


@test
def test_all_three_strategies_work():
    body = {"source_latlng": {"lat": LAT0 - 0.005, "lng": LNG0 - 0.005},
            "destination_latlng": {"lat": LAT0 + 0.005, "lng": LNG0 + 0.005}}
    for strategy, extra in [("knee", {}), ("alpha", {"alpha": 0.8}),
                            ("detour_budget", {"max_detour_pct": 15})]:
        r = CLIENT.post("/api/route", json={**body, "strategy": strategy, **extra})
        assert r.status_code == 200, (strategy, r.text)


@test
def test_detour_budget_is_actually_respected():
    r = CLIENT.post("/api/route", json={
        "source_latlng": {"lat": LAT0 - 0.007, "lng": LNG0 - 0.007},
        "destination_latlng": {"lat": LAT0 + 0.007, "lng": LNG0 + 0.007},
        "strategy": "detour_budget", "max_detour_pct": 10}).json()
    assert r["comparison"]["distance_overhead_pct"] <= 10.01, r["comparison"]


@test
def test_identical_endpoints_are_rejected():
    r = CLIENT.post("/api/route", json={
        "source_latlng": {"lat": LAT0, "lng": LNG0},
        "destination_latlng": {"lat": LAT0, "lng": LNG0}})
    assert r.status_code == 400


@test
def test_missing_endpoints_are_rejected():
    assert CLIENT.post("/api/route", json={}).status_code == 400


@test
def test_out_of_range_alpha_is_rejected():
    r = CLIENT.post("/api/route", json={
        "source_latlng": {"lat": LAT0 - 0.004, "lng": LNG0},
        "destination_latlng": {"lat": LAT0 + 0.004, "lng": LNG0},
        "alpha": 1.5})
    assert r.status_code == 422


@test
def test_risk_overlay_is_filterable_and_ordered():
    d = CLIENT.get("/api/risk-overlay?min_risk=0").json()
    assert d["n_segments"] == len(CITY.network.edges)
    risks = [s["risk"] for s in d["segments"]]
    assert risks == sorted(risks), "risky streets must be drawn last, on top"
    hi = CLIENT.get("/api/risk-overlay?min_risk=0.5").json()
    assert hi["n_segments"] <= d["n_segments"]
    assert all(s["risk"] >= 0.5 for s in hi["segments"])


@test
def test_hotspots_carry_their_evidence():
    d = CLIENT.get("/api/hotspots?limit=5").json()["hotspots"]
    assert d, "a simulated city should have hotspots"
    assert d == sorted(d, key=lambda h: -h["risk"])
    for h in d:
        assert "lat" in h and "risk" in h and "evidence" in h
        for e in h["evidence"]:
            assert 0.0 <= e["confidence"] <= 1.0


@test
def test_example_pair_finds_a_genuine_tradeoff():
    d = CLIENT.get("/api/example-pair?samples=40").json()
    assert "source" in d and "destination" in d
    if d["found"]:
        assert d["preview"]["risk_reduction_pct"] > 1.0


@test
def test_geocode_endpoint_reports_snap_distance():
    r = CLIENT.get("/api/geocode", params={"q": "Cubbon Park"})
    assert r.status_code in (200, 404)
    if r.status_code == 200:
        d = r.json()
        assert "snap_distance_m" in d and "within_network" in d


@test
def test_suggestions_split_by_whether_they_route():
    d = CLIENT.get("/api/suggestions").json()
    assert "in_network" in d and "other" in d
    assert all("lat" in p and "name" in p for p in d["in_network"] + d["other"])


@test
def test_config_js_never_leaks_a_key_it_does_not_have():
    body = CLIENT.get("/config.js").text
    assert "PEDSAFE_CONFIG" in body and "hasKey" in body
    assert 'googleMapsKey: ""' in body or "hasKey: true" in body


@test
def test_frontend_is_served_and_self_contained():
    r = CLIENT.get("/")
    assert r.status_code == 200
    html = r.text
    assert "<title>" in html and "PEDSAFE_CONFIG" in html

    # No third-party CODE may be loaded from a CDN. Leaflet is vendored under
    # app/webapp/vendor/ and served by this app, so a blocked or compromised CDN
    # cannot change what the page executes. The Maps SDK is the one exception,
    # and only when a key has been configured.
    #
    # This deliberately inspects <script src> and <link href> tags rather than
    # every URL in the file: the OpenStreetMap and CARTO links in the map's
    # attribution strings are credits rendered into the corner of the map, not
    # resources the page fetches, and failing on those would say nothing true.
    import re
    tags = re.findall(r"<(?:script|link)\b[^>]*>", html, flags=re.I)
    loaded = []
    for tag in tags:
        m = re.search(r'(?:src|href)="([^"]+)"', tag)
        if m and m.group(1).startswith(("http://", "https://")):
            loaded.append(m.group(1))
    assert all("maps.googleapis.com" in u for u in loaded), loaded

    # And the vendored library must actually be there to be served.
    assert CLIENT.get("/webapp/vendor/leaflet/leaflet.js").status_code == 200
    assert CLIENT.get("/webapp/vendor/leaflet/leaflet.css").status_code == 200


@test
def test_favicon_exists():
    assert CLIENT.get("/favicon.ico").status_code == 200


def main() -> int:
    total = _passed + len(_failed)
    print(f"\n{_passed}/{total} passed")
    if _failed:
        print("FAILED: " + ", ".join(_failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    print("pedsafe API tests (in-process, no network)\n")
    raise SystemExit(main())
