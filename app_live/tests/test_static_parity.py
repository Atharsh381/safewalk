"""The GitHub Pages build scores routes in the browser (static_api.js). It must give exactly the same
numbers as the Python server. Runs only where Node.js is installed."""
import json, os, shutil, subprocess, sys, tempfile
from datetime import datetime
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app_live.geo import Proj  # noqa
from app_live.scoring import Features, score_route  # noqa

JS = Path(__file__).resolve().parents[1] / "static" / "static_api.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python():
    c = [(12.97, 77.59 + i * 0.0002) for i in range(60)]
    osm = {"elements": [
        {"type": "way", "id": 1, "tags": {"highway": "residential", "lit": "no", "sidewalk": "both"}, "geometry": [{"lat": p[0], "lon": p[1]} for p in c[:30]]},
        {"type": "way", "id": 2, "tags": {"highway": "primary"}, "geometry": [{"lat": p[0], "lon": p[1]} for p in c[29:]]},
        {"type": "node", "id": 3, "lat": c[40][0], "lon": c[40][1], "tags": {"shop": "bakery", "opening_hours": "Mo-Sa 08:00-23:00"}},
        {"type": "node", "id": 4, "lat": c[45][0], "lon": c[45][1], "tags": {"amenity": "police"}},
        {"type": "node", "id": 5, "lat": c[50][0], "lon": c[50][1], "tags": {"highway": "street_lamp"}},
        {"type": "node", "id": 6, "lat": c[52][0], "lon": c[52][1], "tags": {"highway": "bus_stop"}}]}
    keys = ["score", "factors", "coverage", "lit_share", "footpath_share", "busy_share"]
    py = {}
    for name, w in (("night", datetime(2026, 12, 12, 22, 0)), ("day", datetime(2026, 12, 14, 11, 0))):
        s = score_route(c, Features(osm, Proj(12.97, 77.59)), w, [])
        py[name] = {k: s[k] for k in keys} | {"dark": len(s["dark_stretches"]), "iso": len(s["isolated_stretches"])}
    data = Path(tempfile.mkdtemp()) / "d.json"
    data.write_text(json.dumps({"osm": osm, "coords": c}))
    script = f"""global.window={{fetch:()=>{{}}}};global.location={{href:"http://x/",origin:"http://x"}};
require({json.dumps(str(JS))});const S=window.PedSafeStatic,d=require({json.dumps(str(data))});
const W={{night:{{hour:22,wd:5,minute:1320}},day:{{hour:11,wd:0,minute:660}}}};const o={{}};
for(const k in W){{const s=S.scoreRoute(d.coords,S.Features(d.osm,S.Proj(12.97,77.59)),W[k]);
o[k]={{score:s.score,factors:s.factors,coverage:s.coverage,lit_share:s.lit_share,footpath_share:s.footpath_share,busy_share:s.busy_share,dark:s.dark_stretches.length,iso:s.isolated_stretches.length}};}}
console.log(JSON.stringify(o));"""
    js = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert js == py
