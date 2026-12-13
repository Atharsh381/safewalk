#!/usr/bin/env python3
"""
Build the GitHub Pages (static) version of PedSafe into ./site

    python tools/build_pages.py            # then open site/index.html via any static server

Same app as app_live/, but without the Python server: app_live/static/static_api.js answers the /api/*
calls in the browser (identical scoring; see app_live/tests/test_static_parity.py). Community reports
and live-share links need the server, so the static build replaces them with a one-tap
"send my location" message.

The map is MapLibre + OpenFreeMap vector tiles: no API key needed.
Optional: PEDSAFE_API_URL (repository variable) = URL of the deployed Python server (e.g. on Render). When set,
the Pages site shows and accepts shared community reports and live-share links through that server.
"""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "app_live" / "static"
OUT = ROOT / "site"


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT / "static", ignore=shutil.ignore_patterns("share.html", "privacy.html", "sw.js", "index.html"))
    api = os.environ.get("PEDSAFE_API_URL", "").strip().rstrip("/")
    inject = ('<script>window.PEDSAFE_STATIC=true;window.PEDSAFE_API=' + json.dumps(api) + ';</script>\n'
              '<script src="static/static_api.js"></script>\n<script src="static/map.js"></script>')
    html = (SRC / "index.html").read_text().replace('<script src="static/map.js"></script>', inject)
    assert "static_api.js" in html
    (OUT / "index.html").write_text(html)
    (OUT / "404.html").write_text(html)
    shutil.copy(SRC / "privacy.html", OUT / "privacy.html")
    shutil.copy(SRC / "sw.js", OUT / "sw.js")
    (OUT / ".nojekyll").write_text("")
    (OUT / "manifest.webmanifest").write_text(json.dumps({
        "id": "./", "name": "PedSafe: walk safer", "short_name": "PedSafe", "start_url": "./?source=app", "scope": "./",
        "display": "standalone", "orientation": "portrait", "background_color": "#ffffff", "theme_color": "#0f766e",
        "description": "Safer walking routes from real street-lighting, footpath and open-shop data, with SOS, check-in timer and fake call.",
        "icons": [{"src": "static/icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "static/icon-512.png", "sizes": "512x512", "type": "image/png"},
                  {"src": "static/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"}],
        "shortcuts": [{"name": "SOS", "url": "./?sos=1"}]}, indent=1))
    n = sum(1 for _ in OUT.rglob("*") if _.is_file())
    print(f"built {OUT} ({n} files){' | reports/live share via ' + api if api else ''}")


if __name__ == "__main__":
    main()
