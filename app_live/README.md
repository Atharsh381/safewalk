# PedSafe Live: real-world pedestrian safety app (Bengaluru)

A mobile-first web app that plans **safer walking routes** and keeps the walker connected to help.
Everything shown to the user comes from a named, real source, or is clearly labelled.

## What changed from the research app, and why

| Before (`app/serve.py`) | Problem | Now (`app_live/`) |
|---|---|---|
| "Highest-risk locations": *Bengaluru CCTV (bcam_0110), 34 detections, mainly RoadAccidents* | The detections were 3D-CNN outputs on **UCF-Crime videos (US footage)**, randomly assigned to Bengaluru camera positions, with simulated timestamps. Users saw incidents that never happened there. | **Removed from the user app.** No crime incidents are shown, because Bengaluru police publish no geocoded incident data. The research code is untouched for the paper. |
| Routing only inside a 3.5 km extract | Most trips were refused | Walking routes anywhere via OpenStreetMap (FOSSGIS OSRM, foot profile); the cached extract is the offline fallback |
| Risk = simulated detections | Not real | Score from **real OSM evidence**: street lamps, `lit=*`, sidewalks, open shops (opening hours), transit, police, plus community reports labelled **unverified** |
| Unknown streets looked safe | Misleading | Unknown = neutral, and the app shows **data coverage** ("lighting known for 58% of this route") |
| Leaflet / offline renderer | Hard to use on a phone | Smooth **vector map** (MapLibre + OpenFreeMap, OpenStreetMap data, **no API key**), one-tap **Open in Google Maps** navigation that follows the safer route (waypoints) |

## Features
* **Search, or pick on the map / use GPS**, then up to 3 options labelled *Safest / Balanced / Fastest*: score 0–100, time, extra minutes, % lit, % footpath, % busy, dark stretches, reports on route, plain-language "why this route".
* **Leaving later**: pick a time; after 7 pm lighting and open shops weigh more.
* **Turn-by-turn walking mode**: live GPS, voice prompts, off-route re-planning, alerts **before** poorly lit or reported stretches, screen kept awake, "Simulate (demo)" for presentations.
* **SOS** (press and hold): call 112 / 100 / 1091 / 108, WhatsApp/SMS to trusted contacts with a **live-location link**, loud alarm, nearest police and hospitals.
* **Live location sharing**: contacts open `/s/<id>` and see you move, your status (walking / arrived / SOS) and the destination. Expires after 8 h.
* **Check-in timer**: alarm and SOS screen if you don't confirm you're safe.
* **Fake incoming call** to leave an uncomfortable situation.
* **Report an unsafe spot** (poor lighting, harassment, snatching, isolated stretch, broken footpath, stray dogs, dangerous crossing). Anonymous and unverified; others confirm or mark it fixed; expires after 60 days. Rate-limited.
* **Nearby help**: police, hospitals, clinics, pharmacies, fuel stations from OpenStreetMap with call / walk-here buttons.
* Installable (web manifest); trusted contacts stay on the phone (localStorage).

## Demo incidents (for presentations)
The **Run demo** button and the **Demo incidents** chip load `static/demo_incidents.json`, built by
`python tools/build_demo_incidents.py` from the project's research dataset: 3,576 crime detections of the
3D-CNN on UCF-Crime test videos, grouped into 505 incidents at 98 of 921 real Bengaluru camera positions.
The videos were *assigned* to cameras, so these are **simulated incidents**; the app shows a "DEMO DATA"
label whenever they are visible. They feed a risk field (severity x confidence, Gaussian sigma = 120 m) that
lowers route scores, and extra route candidates are generated around incident sites. Demo trip (10 pm):
fastest route passes 113 simulated incidents at 9 sites, the safest 3, for about +9% distance.
Walks are limited to 10 km from the start.

## Run
```bash
pip install -r requirements-live.txt
uvicorn app_live.server:app --reload          # http://127.0.0.1:8000
python -m pytest app_live/tests               # 10 tests
```
Location needs `https://` or `localhost`. To test on your phone over Wi-Fi, use the Render URL.

## Deploy on Render (your existing service)
1. Push this folder to the GitHub repo connected to Render.
2. In the service settings set **Build command** `pip install -r requirements-live.txt` and **Start command**
   `uvicorn app_live.server:app --host 0.0.0.0 --port $PORT` (or create a new service from `render.yaml`).
3. No API keys are needed: the map is MapLibre + OpenFreeMap vector tiles.
4. Community reports are stored in SQLite under `PEDSAFE_DATA_DIR`. The free plan loses them on each
   redeploy; attach a disk to keep them.

## Data sources (all free, no key)
| Use | Service | Note |
|---|---|---|
| Walking routes | routing.openstreetmap.de (FOSSGIS OSRM, foot) | community-run, best effort; cached 7 days |
| Lamps, sidewalks, shops, transit, police | Overpass API (OpenStreetMap) | cached 3 days; failure → routes shown **without** scores, never fake scores |
| Place search | Photon (komoot), Nominatim fallback | cached |
| Basemap | OpenFreeMap vector tiles (MapLibre GL JS, bundled); OSM raster fallback | free, no key, attribution shown |

## Honest limits (say these in the viva)
* The score measures the **walking environment** (Safetipin audit factors), not crime probability.
* OpenStreetMap is volunteer-mapped; coverage varies street by street, and the app shows it.
* Community reports are unverified and can be wrong or abused; confirmations, "fixed" votes, expiry and rate limits reduce this.
* The app cannot send SMS by itself (that needs a paid gateway); the user taps Send in WhatsApp/SMS.
* For heavy use, self-host OSRM and Overpass instead of the public servers.
