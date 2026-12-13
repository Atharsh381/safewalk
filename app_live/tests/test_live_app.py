"""Tests for PedSafe Live. Network services are replaced by small recorded/synthetic fixtures
(test-only; the app itself never invents data)."""
import json, os, sys, tempfile
from datetime import datetime
from pathlib import Path

FIX = Path(__file__).parent / "fixtures"
os.environ["PEDSAFE_FIXTURES"] = str(FIX)
os.environ["PEDSAFE_DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app_live.scoring import open_at, Features, score_route  # noqa
from app_live.geo import Proj, sample_path, path_length, overlap_ratio  # noqa
from app_live.offline_router import graph  # noqa

IST_NIGHT = datetime(2026, 12, 12, 22, 0)
IST_DAY = datetime(2026, 12, 12, 11, 0)


def test_opening_hours():
    sat10pm = datetime(2026, 12, 12, 22, 0)   # Saturday
    assert open_at("24/7", sat10pm) is True
    assert open_at("Mo-Su 09:00-23:00", sat10pm) is True
    assert open_at("Mo-Fr 09:00-21:00", sat10pm) is False
    assert open_at("Mo-Sa 10:00-21:00; Su off", sat10pm) is False
    assert open_at("18:00-02:00", sat10pm) is True
    assert open_at("sunrise-sunset", sat10pm) is None
    assert open_at("", sat10pm) is None


def _line(n=50):  # straight 1 km street going east
    return [(12.97, 77.59 + i * 0.0002) for i in range(n)]


def _osm(lamps_upto=0.5, lit=None, shops=0):
    pts = _line()
    els = [{"type": "way", "id": 1, "tags": {"highway": "residential", **({"lit": lit} if lit else {})},
            "geometry": [{"lat": p[0], "lon": p[1]} for p in pts]}]
    k = int(len(pts) * lamps_upto)
    els += [{"type": "node", "id": 100 + i, "lat": pts[i][0] + 0.00005, "lon": pts[i][1], "tags": {"highway": "street_lamp"}}
            for i in range(0, k, 1)]
    els += [{"type": "node", "id": 500 + i, "lat": pts[10][0], "lon": pts[10][1] + i * 1e-5,
             "tags": {"shop": "convenience", "opening_hours": "24/7"}} for i in range(shops)]
    return {"elements": els}


def test_lighting_share_and_dark_stretch():
    F = Features(_osm(0.5), Proj(12.97, 77.59))
    s = score_route(_line(), F, IST_NIGHT, [])
    assert 40 <= s["lit_share"] <= 60, s["lit_share"]
    assert s["coverage"]["light"] >= 40
    s2 = score_route(_line(), Features(_osm(0.0, lit="no"), Proj(12.97, 77.59)), IST_NIGHT, [])
    assert s2["lit_share"] == 0 and s2["dark_stretches"], "unlit street must produce a dark stretch at night"
    assert s2["score"] < s["score"]


def test_unknown_is_not_safe():
    """No data must not score as well as known-good data."""
    none = score_route(_line(), Features(_osm(0.0), Proj(12.97, 77.59)), IST_NIGHT, [])
    good = score_route(_line(), Features(_osm(1.0, lit="yes", shops=6), Proj(12.97, 77.59)), IST_NIGHT, [])
    assert none["coverage"]["light"] == 0
    assert good["score"] > none["score"] + 10


def test_reports_lower_score():
    F = Features(_osm(1.0), Proj(12.97, 77.59))
    base = score_route(_line(), F, IST_NIGHT, [])
    rep = [{"id": 1, "lat": 12.97, "lng": 77.59 + 25 * 0.0002, "category": "harassment", "confirms": 3}]
    hit = score_route(_line(), F, IST_NIGHT, rep)
    assert hit["reports_on_route"] == [1] and hit["score"] < base["score"]


def test_geometry():
    pts = _line()
    L = path_length(pts)
    assert 1000 < L < 1100
    assert abs(sample_path(pts, 20)[-1][1] - L) < 1
    assert overlap_ratio(pts, pts) > 0.95


def test_offline_graph_routes():
    g = graph()
    assert g is not None
    rs = g.routes((12.9756, 77.6066), (12.9763, 77.5929), k=3)
    assert rs and all(r["distance"] > 1000 for r in rs)


# ------------------------------------------------------------------ API
from fastapi.testclient import TestClient  # noqa
from app_live.server import app  # noqa

c = TestClient(app)


def test_config_and_route_offline_fallback():
    assert c.get("/api/config").json()["helplines"][0]["number"] == "112"
    r = c.post("/api/route", json={"origin": {"lat": 12.9756, "lng": 77.6066}, "destination": {"lat": 12.9763, "lng": 77.5929},
                                   "when": "2026-12-12T22:00:00"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["routes"] and "Offline" in d["provenance"]["router"]
    assert d["routes"][0]["label"].startswith("Safest")
    assert "google.com/maps/dir/?api=1" in d["routes"][0]["google_maps_url"]
    assert d["night"] is True and d["routes"][0]["safety"]["score"] >= 0


def test_route_validation():
    far = c.post("/api/route", json={"origin": {"lat": 12.97, "lng": 77.59}, "destination": {"lat": 13.2, "lng": 77.7}})
    assert far.status_code == 400


def test_reports_flow():
    r = c.post("/api/reports", json={"lat": 12.97, "lng": 77.6, "category": "lighting", "note": "<b>dark</b>"})
    assert r.status_code == 200 and r.json()["verified"] is False
    rid = r.json()["id"]
    # duplicate nearby = confirmation, not a new pin (same reporter -> stays 1)
    r2 = c.post("/api/reports", json={"lat": 12.97001, "lng": 77.60001, "category": "lighting"})
    assert r2.json()["id"] == rid
    lst = c.get("/api/reports", params={"s": 12.9, "w": 77.5, "n": 13.0, "e": 77.7}).json()["reports"]
    assert any(x["id"] == rid for x in lst)
    v = c.post(f"/api/reports/{rid}/resolve").json()
    assert v["resolves"] == 1
    assert c.post("/api/reports", json={"lat": 12.97, "lng": 77.6, "category": "bogus"}).status_code == 400


def test_share_flow():
    s = c.post("/api/share", json={"name": "Asha"}).json()
    assert c.post(f"/api/share/{s['id']}", json={"token": "wrong", "lat": 1, "lng": 1}).status_code == 403
    assert c.post(f"/api/share/{s['id']}", json={"token": s["token"], "lat": 12.97, "lng": 77.6, "status": "walking"}).status_code == 200
    d = c.get(f"/api/share/{s['id']}").json()
    assert d["name"] == "Asha" and d["trail"][0][:2] == [12.97, 77.6] and "token" not in d


def test_hotspots_need_known_evidence():
    from app_live.scoring import hotspots
    unlit = Features(_osm(0.0, lit="no"), Proj(12.97, 77.59))
    unknown = Features(_osm(0.0), Proj(12.97, 77.59))
    box = (12.9695, 77.589, 12.9705, 77.600)
    hs = hotspots(unlit, box, IST_NIGHT, [])
    assert hs and all("Street is mapped as unlit" in h["reasons"] for h in hs)
    assert hotspots(unknown, box, IST_NIGHT, []) == [], "missing data must never be painted as a hotspot"


def test_hotspots_endpoint_zoom_guard():
    r = c.get("/api/hotspots", params={"s": 12.9, "w": 77.5, "n": 13.0, "e": 77.7}).json()
    assert r["zoom_in"] is True
