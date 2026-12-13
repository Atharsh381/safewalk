"""The GitHub Pages build scores routes and finds hotspots in the browser (static_api.js). It must give
exactly the same numbers as the Python server. Runs only where Node.js is installed."""
import json, shutil, subprocess, sys, tempfile
from datetime import datetime
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app_live.geo import Proj  # noqa
from app_live.scoring import Features, area_score, hotspots, score_route  # noqa

JS = Path(__file__).resolve().parents[1] / "static" / "static_api.js"


def scene():
    c = [(12.97, 77.59 + i * 0.0002) for i in range(60)]
    park = [(12.9695, 77.5960), (12.9695, 77.5980), (12.9705, 77.5980), (12.9705, 77.5960), (12.9695, 77.5960)]
    osm = {"elements": [
        {"type": "way", "id": 1, "tags": {"highway": "residential", "lit": "no", "sidewalk": "both"}, "geometry": [{"lat": p[0], "lon": p[1]} for p in c[:30]]},
        {"type": "way", "id": 2, "tags": {"highway": "primary", "sidewalk": "no", "maxspeed": "60"}, "geometry": [{"lat": p[0], "lon": p[1]} for p in c[29:45]]},
        {"type": "way", "id": 7, "tags": {"highway": "footway", "tunnel": "yes"}, "geometry": [{"lat": p[0], "lon": p[1]} for p in c[44:50]]},
        {"type": "way", "id": 8, "tags": {"highway": "secondary", "sidewalk": "both", "lit": "yes"}, "geometry": [{"lat": p[0], "lon": p[1]} for p in c[49:]]},
        {"type": "way", "id": 9, "tags": {"leisure": "park", "name": "Test Park"}, "geometry": [{"lat": a, "lon": b} for a, b in park]},
        {"type": "node", "id": 3, "lat": c[40][0], "lon": c[40][1], "tags": {"shop": "bakery", "opening_hours": "Mo-Sa 08:00-23:00"}},
        {"type": "node", "id": 4, "lat": c[45][0], "lon": c[45][1], "tags": {"amenity": "police"}},
        {"type": "node", "id": 5, "lat": c[50][0], "lon": c[50][1], "tags": {"highway": "street_lamp"}},
        {"type": "node", "id": 6, "lat": c[52][0], "lon": c[52][1], "tags": {"highway": "bus_stop"}},
        {"type": "node", "id": 10, "lat": c[55][0], "lon": c[55][1], "tags": {"man_made": "surveillance"}},
        {"type": "node", "id": 11, "lat": c[57][0], "lon": c[57][1], "tags": {"amenity": "pharmacy", "opening_hours": "24/7"}}]}
    reports = [{"id": 1, "lat": c[20][0], "lng": c[20][1], "category": "harassment", "confirms": 2}]
    incidents = [{"id": "s1", "lat": c[10][0] + 0.0004, "lng": c[10][1], "risk": 6.5, "n": 14, "level": "high"},
                 {"id": "s2", "lat": c[35][0], "lng": c[35][1], "risk": 0.9, "n": 3, "level": "medium"},
                 {"id": "s3", "lat": c[35][0] + 0.01, "lng": c[35][1], "risk": 3.0, "n": 9, "level": "high"}]
    audits = [{"id": "S1", "lat": c[30][0], "lng": c[30][1], "safety": 0.15,
               "f": {"light": 0.1, "walk": 0.2, "people": None, "open": 0.25, "traffic": 0.5}},
              {"id": "S2", "lat": c[5][0], "lng": c[5][1], "safety": 0.9,
               "f": {"light": 0.9, "walk": 0.8, "people": 0.8, "open": None, "traffic": 0.7}}]
    obs = [{"id": "o1", "lat": c[40][0], "lng": c[40][1], "factor": "light", "value": 0.0},
           {"id": "o2", "lat": c[48][0], "lng": c[48][1], "factor": "walk", "value": 1.0}]
    return c, osm, reports, incidents, audits, obs


def py_results(c, osm, reports, incidents, audits, obs):
    keys = ["score", "factors", "coverage", "lit_share", "footpath_share", "busy_share", "cctv_share", "reports_on_route", "incidents", "hotspots", "hotspots_high", "score_mean", "score_worst20", "score_range", "confidence", "audits", "unknowns", "observations_used"]
    out = {}
    for name, w in (("night", datetime(2026, 12, 12, 22, 0)), ("day", datetime(2026, 12, 14, 11, 0))):
        F = Features(osm, Proj(12.97, 77.59))
        s = score_route(c, F, w, reports, incidents=incidents, audits=audits, observations=obs)
        out[name] = {k: s[k] for k in keys} | {k: len(s[k]) for k in ("dark_stretches", "isolated_stretches", "unsafe_stretches")}
        out[name]["area"] = area_score(F, (12.9705, 77.596), w, reports, 250, incidents=incidents, audits=audits, observations=obs)
        out[name]["hot"] = [[h["lat"], h["lng"], h["score"], h["level"], h["reasons"]] for h in hotspots(F, (12.9700, 77.5895, 12.9710, 77.6020), w, reports)]
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python():
    c, osm, reports, incidents, audits, obs = scene()
    py = py_results(c, osm, reports, incidents, audits, obs)
    assert py["night"]["observations_used"] == 2
    assert py["night"]["audits"] == {"points": 2, "poor": 1, "good": 1}
    assert py["night"]["area"] and py["night"]["area"]["points"] > 0
    assert py["night"]["incidents"]["count"] == 17 and py["night"]["incidents"]["high"] == 1
    assert py["night"]["hot"], "the scene must contain hotspots at night"
    assert py["night"]["hotspots"], "the route walks through at least one hotspot at night"
    assert py["night"]["unsafe_stretches"] >= 1 and py["night"]["cctv_share"] > 0
    data = Path(tempfile.mkdtemp()) / "d.json"
    data.write_text(json.dumps({"osm": osm, "coords": c, "reports": reports, "incidents": incidents, "audits": audits, "obs": obs}))
    script = f"""global.window={{fetch:()=>{{}}}};global.location={{href:"http://x/",origin:"http://x"}};
require({json.dumps(str(JS))});const S=window.PedSafeStatic,d=require({json.dumps(str(data))});
const W={{night:{{hour:22,wd:5,minute:1320}},day:{{hour:11,wd:0,minute:660}}}};const o={{}};
const K=["score","factors","coverage","lit_share","footpath_share","busy_share","cctv_share","reports_on_route","incidents","hotspots","hotspots_high","score_mean","score_worst20","score_range","confidence","audits","unknowns","observations_used"];
for(const k in W){{const F=S.Features(d.osm,S.Proj(12.97,77.59));const s=S.scoreRoute(d.coords,F,W[k],d.reports,d.incidents,d.audits,d.obs);o[k]={{}};
for(const q of K)o[k][q]=s[q];for(const q of ["dark_stretches","isolated_stretches","unsafe_stretches"])o[k][q]=s[q].length;
o[k].area=S.areaScore(F,[12.9705,77.596],W[k],d.reports,250,40,d.incidents,d.audits,d.obs);o[k].hot=S.hotspots(F,[12.9700,77.5895,12.9710,77.6020],W[k],d.reports).map(h=>[h.lat,h.lng,h.score,h.level,h.reasons]);}}
console.log(JSON.stringify(o));"""
    js = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert js == py


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_avoid_points_match():
    from app_live.server import _avoid_points
    sites = [{"id": "a", "lat": 12.9751, "lng": 77.6080, "risk": 9.8, "level": "high"},
             {"id": "b", "lat": 12.9752, "lng": 77.6150, "risk": 21.1, "level": "high"},
             {"id": "c", "lat": 12.9900, "lng": 77.6100, "risk": 5.0, "level": "high"}]
    a, b = (12.9748, 77.6000), (12.9755, 77.6230)
    py = [[round(x, 7) for x in p] for p in _avoid_points(a, b, sites)]
    script = f"""global.window={{fetch:()=>{{}}}};global.location={{href:"http://x/",origin:"http://x"}};
require({json.dumps(str(JS))});const p=window.PedSafeStatic.avoidPoints({json.dumps(list(a))},{json.dumps(list(b))},{json.dumps(sites)});
console.log(JSON.stringify(p.map(q=>q.map(x=>Math.round(x*1e7)/1e7))));"""
    js = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert len(py) == 4 and js == py
