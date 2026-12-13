# From demo to real system — the three remaining areas

This is the operational guide for replacing simulated data with real data. It
assumes `README.md` for how the system works; this covers only what to run.

Everything here needs internet on **your** machine. Nothing needs a paid
account except Google Maps, which is optional.

---

## Quick start: run the real app in two minutes, offline

```bash
pip install fastapi "uvicorn[standard]" numpy PyYAML opencv-python matplotlib
python tools/build_city.py --area koramangala --demo-network
python app/serve.py --city data/cities/koramangala_demo.json
```

Open <http://127.0.0.1:8000>, click **✨ Example**. You get a real routing
result over real Bengaluru coordinates, with the built-in map renderer.

Two banners will tell you what is not yet real: the streets are generated and
the detections are simulated. The rest of this document removes both.

---

## Area 1 — Real crime detection

### 1.1 Train

Open `notebooks/train_ucf_crime.ipynb` on **Kaggle** (GPU) with the dataset
`minhajuddinmeraj/anomalydetectiondatasetucf` added, or on Colab.

The notebook inspects the dataset before assuming anything about it — Kaggle
mirrors of UCF-Crime differ (some ship `.mp4`, some ship extracted frames, some
pre-split into `Train/Test`). Cell 4 reports which you have.

Expect **4–10 hours** for 12 epochs on a T4, depending on dataset size.

### 1.2 The two traps that decide whether your numbers are real

| Trap | What happens | Handled by |
|---|---|---|
| Splitting by **clip** instead of by video | Near-identical frames land in train *and* test. Test accuracy comes out at 95%+ and means nothing. | `split_by_video()` — the notebook asserts no video crosses splits |
| Tuning the threshold on **test** | Test becomes a second validation set; every reported number is optimistic. | `sweep_threshold()` is run on the **validation** split |

### 1.3 Expected results, honestly

Published UCF-Crime work reports **AUC around 0.75–0.85** for binary anomaly
detection using multiple-instance learning. Full 14-way clip classification
with hard video-level splits is a **harder** problem, and macro-F1 in the
**0.25–0.45** range is a realistic outcome.

If you see 0.9+, something is wrong — check the split first.

The reason is in `dataset.py`: UCF-Crime videos are untrimmed. A 12-minute
"Robbery" video may contain 8 seconds of robbery, so most clips inheriting that
label show nothing unusual. The correct fix is multiple-instance learning
(Sultani et al., 2018); the interface is sketched at `dataset.MILBagSampler`.
Report this as a known limitation rather than hiding it.

### 1.4 Bring the results back

The notebook's last cell bundles `best.pt`, `detections.json`,
`confusion_matrix.png` and `camera_deployment.json`. Download and copy them
into `outputs/`.

---

## Area 2 — Real map and location data

### 2.1 Real roads

```bash
pip install osmnx
python tools/build_city.py --area koramangala
```

OpenStreetMap, free, no API key. Available areas: `koramangala`,
`indiranagar`, `mg_road`, `whitefield`, `jayanagar`, `electronic_city`,
`central_bengaluru`. Any other place:

```bash
python tools/build_city.py --point 12.9716,77.5946 --radius 2500
python tools/build_city.py --place "Jayanagar, Bengaluru, India"
```

Downloads are cached under `data/cache/osm/`. **Commit that cache** — it makes
your results reproducible by anyone, with no internet.

### 2.2 Cameras

Default: cameras at the busiest real intersections, spread at least 250 m
apart. Real coordinates, plausible positions, not surveyed.

If you can obtain actual CCTV locations, use them:

```bash
python tools/build_city.py --area koramangala --camera-csv data/raw/cameras.csv
```

CSV columns: `id,lat,lng,name`. Cameras more than 200 m from any street are
rejected rather than dragged onto one.

### 2.3 The assumption you must state in the report

UCF-Crime videos carry **no geographic metadata**. No field, no supplement, no
paper says where any clip was filmed. So the link *video → camera position* is
assigned by you, not measured.

`build_city.py` writes `*_deployment.json` recording exactly which videos went
to which camera, and prints a banner. Include it. The defensible claim is:

> "We deployed the trained detector across a real street network and attributed
> held-out test footage to each camera position; the assignment is recorded in
> `camera_deployment.json`."

Not: "these crimes happened in Koramangala."

### 2.4 Real crime data — read before planning around it

**Verify availability before you build your report on it.** What street-level
routing needs is *incident-level* data: one row per offence with latitude,
longitude, category and date. India generally does not publish that. NCRB
publishes aggregate counts per city per year, with **no coordinates** — you
cannot build a street-level risk surface from those.

Three outcomes, in descending order of quality:

**A — incident-level data with coordinates exists.**
```bash
python tools/build_city.py --area koramangala \
    --detections outputs/detections.json \
    --crime-csv data/raw/crime.csv \
    --crime-lat-col latitude --crime-lng-col longitude \
    --crime-date-col date --crime-category-col primary_type
```
Column names are flags because every publisher names them differently. The
build prints a category-mapping table — put it in the report; it is the audit
trail for how someone else's taxonomy was folded into UCF-Crime's 14 classes.

**B — only ward/zone aggregates exist.** Use
`crime_data.load_ward_aggregates()` with ward centroids. Each ward becomes one
evidence point weighted by its count. Say "ward-resolution" in the report: it
can rank neighbourhoods, not streets.

**C — nothing usable is published.** Use model detections alone — which is what
your objectives actually ask for ("risk scores based on the **detected** crime
activities"). Then run a *separate, clearly labelled* validation experiment on
a foreign city's open data to show the risk model works on real incidents:

```python
from pedsafe.geo.crime_data import print_sources
print_sources()   # UK Police, Chicago, NYC — all free, all incident-level
```

This is a documented data-availability limitation, not a failure. Examiners
respect it far more than invented data.

**Never fabricate Bengaluru crime coordinates and present them as real.** It is
the one mistake here that would be dishonest rather than merely imprecise.

---

## Area 3 — The complete application

### 3.1 Run it

```bash
python tools/build_city.py --area koramangala --detections outputs/detections.json
python app/serve.py --city data/cities/koramangala.json
```

### 3.2 Google Maps (optional)

The app works without a key — a built-in renderer draws the network directly,
no tiles, no internet. To use Google Maps instead:

1. <https://console.cloud.google.com/> → new project
2. Enable **Maps JavaScript API** (that alone; geocoding is server-side via
   OpenStreetMap, so you do not need the Geocoding or Directions APIs)
3. **APIs & Services → Credentials → Create credentials → API key**
4. Restrict it: **HTTP referrers** → `localhost:8000/*`, and
   **API restrictions** → Maps JavaScript API only
5. Create `.env` in the project root:
   ```
   GOOGLE_MAPS_API_KEY=your_key_here
   ```
6. Restart the server.

`.env` is in `.gitignore`. The key is served to the browser at request time and
never written into any file on disk. If it ever reaches a public repo, rotate
it — old commits keep it forever.

### 3.3 What the app gives you

| Requirement | Where |
|---|---|
| Source / destination input | Text with landmark autocomplete, or coordinates |
| Find Safe Route | The button, or Enter in either field |
| 🟢 Recommended safe route | Solid green |
| 🔵 Shortest route | Dashed blue |
| 📏 Distance · ⏱️ Walking time | Both route cards |
| ⚠️ Risk level | Mean risk + banded label + worst stretch |
| 📊 Risk reduction | The three headline tiles |
| 📍 High-risk locations | Sidebar list and map markers, click to zoom |
| 📝 Why this route | Full narrative, naming avoided hotspots and their detections |

Plus: a risk layer over every street, three routing strategies, and a
provenance panel that states where every number came from.

### 3.4 API

`http://127.0.0.1:8000/docs` for interactive docs.

| Endpoint | Purpose |
|---|---|
| `POST /api/route` | The main one: recommend and explain |
| `GET /api/city` | Bounds, cameras, provenance |
| `GET /api/risk-overlay` | Every street with its risk |
| `GET /api/hotspots` | Riskiest places with evidence |
| `GET /api/geocode?q=` | Text → coordinates → graph node |
| `GET /api/example-pair` | An OD pair that demonstrates the trade-off |

---

## Reproducibility

Pin the reference clock for anything that goes in the report:

```bash
python tools/build_city.py --area koramangala --now 2026-08-20T18:00:00Z
python experiments/baseline/run_evaluation.py --now 2026-08-20T18:00:00Z
```

Output is then byte-for-byte identical between runs.

---

## Before you submit

- [ ] macro-F1 from the **test** split; no test video seen in training
- [ ] `detection_threshold` tuned on **validation**
- [ ] Road network from OpenStreetMap (no `--demo-network`), cache committed
- [ ] `camera_deployment.json` included and its assumption stated
- [ ] Crime-data outcome (A / B / C) stated explicitly with its resolution
- [ ] Category-mapping table included if real crime data was used
- [ ] Routing evaluated over ≥30 unbiased OD pairs, not the example pair
- [ ] Figures regenerated with a pinned `--now`
- [ ] `.env` not committed; API key restricted
