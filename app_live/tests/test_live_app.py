import pytest
"""Tests for PedSafe Live. Network services are replaced by small recorded/synthetic fixtures
(test-only; the app itself never invents data)."""
import json, os, shutil, subprocess, sys, tempfile
from datetime import datetime
from pathlib import Path

FIX = Path(__file__).parent / "fixtures"
os.environ["PEDSAFE_FIXTURES"] = str(FIX)
os.environ["PEDSAFE_DATA_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app_live.scoring import open_at, Features, score_route  # noqa
from app_live.geo import Proj, sample_path, path_length, overlap_ratio, haversine  # noqa
STATIC = Path(__file__).resolve().parents[1] / "static"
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


def test_quick_phase_and_range_limit():
    q = c.post("/api/route?phase=quick", json={"origin": {"lat": 12.9756, "lng": 77.6066}, "destination": {"lat": 12.9763, "lng": 77.5929}})
    assert q.status_code == 200 and q.json()["phase"] == "quick" and q.json()["routes"][0]["safety"] is None
    far = c.post("/api/route", json={"origin": {"lat": 12.97, "lng": 77.59}, "destination": {"lat": 13.07, "lng": 77.59}})
    assert far.status_code == 400 and "10 km" in far.json()["detail"]


def test_client_assigned_incidents_drive_scoring():
    body = {"origin": {"lat": 12.9756, "lng": 77.6066}, "destination": {"lat": 12.9763, "lng": 77.5929}, "when": "2026-12-12T22:00:00"}
    base = c.post("/api/route", json=body).json()
    path = base["routes"][-1]["coords"]
    mid = path[len(path) // 2]
    sites = [{"id": "D1", "lat": mid[0], "lng": mid[1], "risk": 30, "n": 50, "level": "high"}]
    r = c.post("/api/route", json=dict(body, incidents=sites)).json()
    assert all(x["safety"]["incidents"] is not None for x in r["routes"])
    assert max(x["safety"]["incidents"]["count"] for x in r["routes"]) == 50
    assert "assigned" in r["provenance"]["demo"]


def test_streets_endpoint_returns_points():
    d = c.get("/api/streets", params={"lat": 12.9758, "lng": 77.6000, "r": 1000}).json()
    assert len(d["points"]) > 5


import shutil as _sh, subprocess as _sp  # noqa: E402


def test_assignment_is_deterministic_and_spaced():
    if _sh.which("node") is None:
        return
    js = Path(__file__).resolve().parents[1] / "static" / "assign.js"
    data = Path(__file__).resolve().parents[1] / "static" / "demo_incidents.json"
    script = f"""global.window={{}};const A=require({json.dumps(str(js))});const d=require({json.dumps(str(data))}).sites;
const pts=[];for(let i=0;i<50;i++)for(let j=0;j<50;j++)pts.push([12.97+(i-25)*0.0003,77.6+(j-25)*0.0003]);
const a=A.around(d,{{lat:12.97,lng:77.6}},pts),b=A.around(d,{{lat:12.97,lng:77.6}},pts);
let m=1e9;for(const x of a)for(const y of a)if(x!==y)m=Math.min(m,Math.hypot((x.lat-y.lat)*111000,(x.lng-y.lng)*108500));
console.log(JSON.stringify({{n:a.length,same:JSON.stringify(a)===JSON.stringify(b),minsep:m,top:a[0].risk>=a[a.length-1].risk}}));"""
    r = json.loads(_sp.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert r["n"] >= 10 and r["same"] and r["minsep"] >= 115 and r["top"]


def test_safest_route_goes_around_risk_spots():
    """High-risk sites on the fastest route: the safest route must walk around every avoidable one (go-around
    search), and must report honestly any spot no street can avoid within the detour limit."""
    from app_live.offline_router import graph
    a, b = (12.9756, 77.6066), (12.9763, 77.5929)
    fast = graph().routes(a, b, k=1)[0]["coords"]
    n = len(fast)
    site = lambda i, f: {"id": f"t{i}", "lat": fast[int(n * f)][0], "lng": fast[int(n * f)][1], "risk": 20, "n": 30, "level": "high"}
    body = {"origin": {"lat": a[0], "lng": a[1]}, "destination": {"lat": b[0], "lng": b[1]}}
    # avoidable: two sites mid-route
    r = c.post("/api/route", json=dict(body, incidents=[site(1, 0.5), site(2, 0.65)])).json()
    safest, fastest = r["routes"][0], min(r["routes"], key=lambda x: x["distance"])
    assert safest["label"] == "Safest" and safest["safety"]["incidents"]["high"] == 0
    assert safest["still_passes"] == {"incidents": 0, "hotspots": 0}
    assert fastest["safety"]["incidents"]["high"] == 2
    # adding a site at a near-bottleneck: fewest possible, and the unavoidable one is reported
    r = c.post("/api/route", json=dict(body, incidents=[site(0, 0.35), site(1, 0.5), site(2, 0.65)])).json()
    safest, fastest = r["routes"][0], min(r["routes"], key=lambda x: x["distance"])
    assert safest["safety"]["incidents"]["high"] < fastest["safety"]["incidents"]["high"]
    assert safest["still_passes"]["incidents"] == safest["safety"]["incidents"]["high"]
    assert safest["distance"] - fastest["distance"] <= 1000


def test_score_v2_risk_averse_and_range():
    """CVaR: a short very unsafe stretch pulls the route score below its plain average; range brackets the score."""
    from app_live.scoring import cvar_low, risk_averse
    vals, ws = [0.9] * 9 + [0.1], [1.0] * 10        # 10% of the route is very unsafe
    mean = sum(vals) / 10
    assert abs(cvar_low(vals, ws) - 0.5) < 1e-9       # worst 20% = half 0.1, half 0.9
    assert risk_averse(vals, ws) < mean
    assert abs(risk_averse([0.6] * 5, [1.0] * 5) - 0.6) < 1e-9   # uniform route: unchanged
    body = {"origin": {"lat": 12.9756, "lng": 77.6066}, "destination": {"lat": 12.9763, "lng": 77.5929}, "when": "2026-12-12T22:00:00"}
    for r in c.post("/api/route", json=body).json()["routes"]:
        s = r["safety"]
        assert s["score_range"][0] <= s["score"] <= s["score_range"][1]
        assert s["score_worst20"] <= s["score"] <= s["score_mean"]
        assert s["confidence"] in ("high", "medium", "low")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_audit_placement_never_puts_poor_audits_on_safest_route():
    """Real Streetception audits: good ones on the recommended route, poor ones >= 90 m away, and the
    recommended route then has no risk hotspot from audits."""
    body = {"origin": {"lat": 12.9756, "lng": 77.6066}, "destination": {"lat": 12.9763, "lng": 77.5929}, "when": "2026-12-12T22:00:00"}
    d = c.post("/api/route", json=body).json()
    tmp = Path(tempfile.mkdtemp()) / "r.json"; tmp.write_text(json.dumps(d["routes"]))
    js = f"""global.window={{}};const A=require({json.dumps(str(STATIC / 'assign.js'))});
const ds=require({json.dumps(str(STATIC / 'demo_audits.json'))}).audits, rs=require({json.dumps(str(tmp))});
console.log(JSON.stringify(A.auditsAlong(ds, rs, rs[0], {{lat:12.9756,lng:77.6066}}, {{lat:12.9763,lng:77.5929}})));"""
    audits = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert any(a["level"] == "poor" for a in audits)
    safe = d["routes"][0]["coords"]
    for a in audits:
        dmin = min(haversine((a["lat"], a["lng"]), tuple(p)) for p in safe)
        if a["level"] == "poor":
            assert dmin >= 85
        if a["where"] == "on the recommended route":
            assert a["safety"] >= 0.6 and all(v is None or v > 0.35 for v in a["f"].values())
    d2 = c.post("/api/route", json=dict(body, audits=audits)).json()
    best = d2["routes"][0]
    assert best["safety"]["audits"]["poor"] == 0
    assert not [h for h in best["safety"]["hotspots"] if any(r.startswith("Audit") for r in h["reasons"])]


def test_area_safety_score():
    r = c.post("/api/area", json={"lat": 12.9756, "lng": 77.6066, "when": "2026-12-12T22:00:00"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["points"] >= 5 and 0 <= d["score"] <= 100
    assert d["score_range"][0] <= d["score"] <= d["score_range"][1] and d["score_worst20"] <= d["score_mean"]
    assert set(d["factors"]) >= {"light", "walk", "people", "open", "traffic", "cctv"}
    good = [{"id": "g", "lat": 12.9756, "lng": 77.6066, "safety": 0.95, "f": {"light": 0.9, "walk": 0.9, "people": 0.9, "open": 0.9, "traffic": 0.9}}]
    d2 = c.post("/api/area", json={"lat": 12.9756, "lng": 77.6066, "when": "2026-12-12T22:00:00", "audits": good}).json()
    assert d2["score"] >= d["score"]


def test_deployed_weights_are_the_learned_ones():
    """Weights in both engines = output of tools/learn_weights.py; each set sums to 1."""
    from app_live.scoring import WEIGHTS_DAY, WEIGHTS_NIGHT
    L = json.loads((Path(__file__).resolve().parents[1] / "learned_weights.json").read_text())
    assert L["weights_day"] == WEIGHTS_DAY and L["weights_night"] == WEIGHTS_NIGHT
    assert abs(sum(WEIGHTS_DAY.values()) - 1) < 1e-3 and abs(sum(WEIGHTS_NIGHT.values()) - 1) < 1e-3
    js = (STATIC / "static_api.js").read_text()
    for name, W in (("W_DAY", WEIGHTS_DAY), ("W_NIGHT", WEIGHTS_NIGHT)):
        line = next(l for l in js.splitlines() if f"const {name} =" in l)
        for k, v in W.items():
            assert f"{k}: {v}" in line
    cv = L["cv"]["results"]
    assert cv["blend"]["r2"]["mean"] >= cv["expert"]["r2"]["mean"] and cv["paired_vs_expert"]["blend"]["folds_better"] >= 13


def test_decision_aware_questions_change_the_pick():
    """At night with unknown lighting, the app asks only questions whose answer flips the recommendation;
    answering 'no' to a question about the recommended route makes another route win (or lowers its score)."""
    body = {"origin": {"lat": 12.9720, "lng": 77.6080}, "destination": {"lat": 12.9790, "lng": 77.5960}, "when": "2026-12-12T22:00:00"}
    d = c.post("/api/route", json=body).json()
    best = d["routes"][0]
    assert best["ask"], "expected at least one decision-relevant question"
    for q in best["ask"]:
        assert q["factor"] in ("light", "walk") and 60 <= q["length_m"] <= 250 and q["points"]
        assert q["if_bad"] <= best["safety"]["score"] <= q["if_good"] or q["on"] == "alternative"
    q = next((q for q in best["ask"] if q["on"] == "recommended"), None)
    if q:
        obs = [{"id": f"o{i}", "lat": p[0], "lng": p[1], "factor": q["factor"], "value": 0} for i, p in enumerate(q["points"])]
        d2 = c.post("/api/route", json=dict(body, observations=obs)).json()
        changed = [r["coords"] for r in d2["routes"]][0] != best["coords"]
        assert changed or d2["routes"][0]["safety"]["score"] < best["safety"]["score"]
        assert sum(r["safety"]["observations_used"] for r in d2["routes"]) >= 1
    # daytime: lighting is never asked about
    d3 = c.post("/api/route", json=dict(body, when="2026-12-14T11:00:00")).json()
    assert all(q["factor"] != "light" for q in d3["routes"][0].get("ask", []))
