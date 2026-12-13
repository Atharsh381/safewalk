> **December 2026: real-world app.** The user-facing app is now [`app_live/`](app_live/README.md):
> real walking routes, safety scored from real OpenStreetMap evidence (lighting, footpaths, open shops,
> transit, police), Google Maps support, SOS, live location sharing, check-in timer, fake call and
> community reports. The old map listed UCF-Crime video detections *assigned* to Bengaluru cameras as if
> they were local incidents; that is no longer shown to users. Run: `uvicorn app_live.server:app`.

# pedsafe — intelligent pedestrian safety routing

> **Paper (October 2026):** the research gap, novelty and findings are in
> [`docs/research/RESEARCH_GAP.md`](docs/research/RESEARCH_GAP.md); the experiment is
> [`experiments/e1_error_propagation/`](experiments/e1_error_propagation/README.md) and the IEEE
> conference draft is in [`paper/`](paper/README.md). The folder layout changed: see §9.

> **October 2026 additions:** [`docs/guides/SAFETY_FEATURES.md`](docs/guides/SAFETY_FEATURES.md) (SOS,
> live tracking, nearby help, From/To limited to the hotspot range),
> [`experiments/model_comparison/`](experiments/model_comparison/README.md) (accuracy, ROC and more for
> nine ML models) and [`docs/research/RESEARCH_2026.md`](docs/research/RESEARCH_2026.md) (which 2026
> algorithm fits PedSafe, and the anomaly-gate hook for it).

> **Novelty extensions (Oct 2026):** see [`docs/research/NOVELTY.md`](docs/research/NOVELTY.md) for the
> decision-level ablation, soft-event network Hawkes model, equity audit,
> value-of-information camera selection, benchmark release package and
> route-level conformal intervals (C1–C6), how to run them on real data, and
> which claims they can and cannot support. Smoke-mode numbers are not results.

> **Research-gap updates (Sept 2026):** see [`docs/research/UPDATES.md`](docs/research/UPDATES.md) for the
> uncertainty-aware extensions (calibration, Dirichlet posterior, network
> risk field, risk-averse routing, semi-synthetic benchmark) and the list of
> blockers to fix before any research claim.
>
> **Live mode:** `python app/serve.py --city data/cities/bengaluru.json --live`
> replays the model's detections as if arriving now and the map updates itself.
> See [`LIVE_MODE.md`](docs/guides/LIVE_MODE.md).


Analyse surveillance video for crime, turn detections into a risk map, and
recommend *and explain* a safer walking route.

```
UCF-Crime  →  3D-CNN  →  crime probability  →  risk score
           →  virtual road network  →  Dijkstra  →  explained safer route
```

Self-contained: no MongoDB, no Redis, no third-party repositories, no billing
account, no API key.

## Start here — the map application

Bengaluru is already built and included, so there is nothing to download and
nothing to configure:

```bash
pip install -r requirements.txt          # or: pip install fastapi "uvicorn[standard]" numpy PyYAML
python app/serve.py --city data/cities/bengaluru.json
```

Then open **http://127.0.0.1:8000** and type a start and a destination.

The map is the real Bengaluru, drawn on OpenStreetMap tiles: real roads, real
junction geometry, real place and landmark labels, with 921 scored locations
and 25,172 scored street segments on top. No Google Maps key is required.
Leaflet is vendored in `app/webapp/vendor/`, so no code is loaded from a CDN —
only the tile images come off the network.

**Entering a start and a destination.** Three ways, all writing to the same two
boxes:

* **Type a place name** — `Cubbon Park`, `Forum Mall Koramangala`,
  `Indiranagar Metro Station`. 25 landmarks inside the loaded extract are
  preloaded and work with no internet; anything else is resolved through
  OpenStreetMap's Nominatim and cached in `data/cache/geocode.json`.
* **Type coordinates** — `12.9716, 77.5946`. Parsed directly, never sent to a
  geocoder, so this works with no internet at all.
* **Click the map** — first click sets the start, the second the destination.

Anything that resolves outside the loaded extract is **refused**, not silently
routed from the nearest edge of the map. The panel also reports how far each
endpoint had to be snapped to reach a real intersection.

The sidebar shows the recommended route against the shortest one, what the
detour costs in distance and minutes, which hotspots it steers around and why,
and where its numbers came from. **Risk layer**, **Shortest route** and
**Hotspots** toggle the map layers; clicking a hotspot in the list flies to it.

If `GOOGLE_MAPS_API_KEY` is set (environment, or a `.env` file — never in
source) the app uses Google Maps instead. With no internet at all it falls back
to a built-in renderer that draws the street network itself. Routing, risk
scores and hotspots are identical in all three cases; only the backdrop
changes.

**Building your own city** — a different area, your own crime data, your own
detections — is covered in **[REAL_WORLD_SETUP.md](docs/guides/REAL_WORLD_SETUP.md)**.

---

## 1. Run it in two minutes

```bash
cd pedsafe
pip install numpy PyYAML opencv-python matplotlib
python experiments/baseline/demo_end_to_end.py
```

This builds a city, simulates three weeks of detections, scores risk, routes a
journey, prints the explanation, and writes the route and network as JSON to
`outputs/routes/`.

It deliberately writes **no HTML**. The browser app above is the interface, and
a static map file on disk is the easiest way to end up reading a number that is
no longer true. Pass `--html` if you want a standalone file anyway.

You do **not** need PyTorch or the dataset for this. That is deliberate — see
§4.

```bash
python tests/test_pedsafe.py         # 28 tests — core engine
python tests/test_geo.py             # 29 tests — real-world geography
python tests/test_api.py             # 17 tests — routing API and frontend
python experiments/baseline/run_evaluation.py     # the full evaluation suite
python -m pedsafe.cli rubric         # the crime severity table
python -m pedsafe.cli route --src N0000 --dst N1111 --strategy detour_budget \
                            --max-detour-pct 20 --html outputs/routes/m.html
```

### Reproducing a figure exactly

The seed fixes the city and the detections, so routes and risk scores are
already deterministic. The one moving part is the clock: the simulator
generates "the last N days **ending now**", so timestamps and the "17 hours
ago" phrasing drift between runs. Pin it with `--now` and the output — HTML and
JSON alike — is byte-for-byte identical:

```bash
python experiments/baseline/demo_end_to_end.py --now 2026-08-20T18:00:00Z
python experiments/baseline/run_evaluation.py  --now 2026-08-20T18:00:00Z
```

Do this for anything that goes in the report. Omit it for a live demo, where
the natural "N hours ago" reads better.

---

## 2. The four objectives, and where each one lives

| # | Objective | Code | Key idea |
|---|---|---|---|
| 1 | Video-based crime detection on UCF-Crime | `pedsafe/detection/` | R3D-18 3D-CNN fine-tuned from Kinetics-400 |
| 2 | Risk scores for pedestrian areas | `pedsafe/risk/scoring.py` | Severity × confidence × time-decay, spread by a Gaussian kernel, combined with noisy-OR |
| 3 | Risk-aware routing algorithm | `pedsafe/routing/dijkstra.py` | Dijkstra on `cost = length × (1 + λ·risk)` |
| 4 | Recommend **and explain** a route | `pedsafe/routing/explain.py` | Names the hotspots avoided and the detections behind them |

Everything else is support: `taxonomy.py` (classes + severity), `config.py`
(every tunable), `network/` (the road graph), `viz/` (the map),
`evaluation/` (does any of it work?).

---

## 3. The three ideas that make this work

Read this section before the code. Each of these is a decision someone will
ask you to defend.

### 3.1 The cost function is multiplicative, not a weighted average

The obvious way to trade safety against distance is

```
cost(e) = α·(risk(e)/risk_max) + (1−α)·(length(e)/length_max)      ✗ broken
```

and it is subtly wrong. The risk term is charged **per edge**, not per metre.
So a 400 m street pays its risk once, but the same 400 m split into four
100 m segments pays four times. Adding a node in the middle of a road — which
changes nothing in the real world — changes the recommended route.

The fix is to make cost **length-additive**:

```
cost(e) = length(e) × (1 + λ · risk(e)),      risk ∈ [0,1],  λ = α/(1−α)
```

Read it as: *walking one metre through a place of risk r feels like walking
(1 + λr) metres.*

- `α = 0` → shortest path, risk ignored
- `α = 0.5` → the worst streets feel twice as long as they are
- `α → 1` → minimise risk almost regardless of distance

This is still the familiar convex trade-off — expand it and you get
`[1/(1−α)] · [(1−α)·length + α·risk·length]`, where the leading factor is the
same positive constant on every edge and so cannot change which path wins. It
is the same objective, written so subdivision cannot break it.
`tests/test_pedsafe.py::test_cost_is_subdivision_invariant` pins this down.

### 3.2 Unobserved ≠ safe

The risk of a street no camera watches is **not zero**. If it were, those
streets would be the cheapest edges in the graph, and the router would
confidently send pedestrians down every unlit alley nobody is watching —
producing the most dangerous possible route while reporting minimum risk.

`risk.unobserved_prior` (default 0.08) is that floor. The explanation also
reports how much of a route is unobserved, so the user is told which parts are
*unknown* rather than *checked and fine*. The uncertainty-aware path replaces
the constant with a wide distribution and marks every street observed or not;
see [§7A](#7a-switching-between-the-legacy-and-uncertainty-aware-paths).

### 3.3 Risk is a relative index, and says so

Crime is rare per clip. A camera processing 240 clips a day sees crime in well
under 1% of them, so any hand-picked absolute saturation constant would either
flatten every camera to ~0 or saturate them all to ~1 — and the "right" value
would change the moment you altered the clip sampling rate.

So by default (`risk.calibration: auto`) the constant is calibrated from the
observed spread across the camera fleet: a camera at the 85th percentile
scores ≈0.63. The units cancel, the model is robust to sampling choices, and
the ranking — which is all Dijkstra uses — is what gets calibrated.

**The honest weakness:** a relative index cannot tell you the whole city is
dangerous. If every camera is equally bad, they all score mid-range. It ranks
places against each other; it is not an absolute measure of danger and must
not be reported as one. Set `calibration: fixed` once you have real deployment
data and a defensible absolute threshold.

---

## 4. Why the detector is decoupled from everything else

The contract between the two halves of the system is one small object:

```python
Detection(camera_id, timestamp, crime_type, confidence, count)
```

That is the *entire* interface. It is why:

- the risk engine, router, explanation and map were all built and tested
  before any model existed;
- the whole pipeline runs in seconds with no GPU and no dataset;
- you can swap R3D-18 for anything else without touching a line downstream.

`pedsafe/risk/simulate.py` fabricates that stream for development. **Every
number it produces is a test fixture, not a result** — it validates the
plumbing, never the model. It reproduces three real properties of urban crime
(concentration, specialisation by location type, spread over time) so that
each part of the risk engine is actually exercised.

---

## 5. Training on UCF-Crime

### 5.1 Dataset preparation

Full dataset (~128 GB): <https://www.crcv.ucf.edu/projects/real-world/> —
research use, check the terms.
Smaller Kaggle mirrors (a few GB) are the sensible starting point.

**This ZIP does not contain UCF-Crime.** Nothing is downloaded or fabricated
for you — you place the real data yourself, in the layout below.

#### Exact expected directory structure

```
data/raw/UCF-Crime/
    Abuse/
        Abuse001.mp4
        Abuse002.mp4
        ...
    Arrest/
        ...
    Arson/
    Assault/
    Burglary/
    Explosion/
    Fighting/
    RoadAccidents/
    Robbery/
    Shooting/
    Shoplifting/
    Stealing/
    Vandalism/
    Normal/
        Normal001.mp4
        ...
```

That is the full 13-anomaly-class + `Normal` taxonomy (`pedsafe/taxonomy.py`,
`UCF_CRIME_CLASSES`) — one folder per class, directly under the dataset root.
The folder name IS the label; there is no separate label file.

Either of these works **inside each class folder**, and you can mix both in
the same run:

```
data/raw/UCF-Crime/Assault/Assault001.mp4        ← a video file
data/raw/UCF-Crime/Assault/Assault002/0001.jpg   ← or a folder of extracted
data/raw/UCF-Crime/Assault/Assault002/0002.jpg     frames, one folder per video
```

Accepted video extensions: `.mp4 .avi .mov .mkv .mpg .mpeg .webm`.
Accepted frame-image extensions: `.jpg .jpeg .png .bmp`.

Folder names are matched **loosely** (`pedsafe/detection/dataset.py::_normalise_class_name`):
case, spaces, underscores and hyphens are ignored, and a trailing class name
with digits (e.g. `Abuse028`) is also recognised. So `Road_Accidents`,
`RoadAccidents`, `roadaccidents` and `NormalVideos` all resolve correctly.
A folder that doesn't match any known class (typos, `README.txt`,
`.DS_Store`, an extra `Labels/` folder some mirrors ship) is **skipped and
reported**, never silently merged into the wrong class.

Root location: you do not have to use `data/raw/UCF-Crime`. See "Dataset
configuration" below for the three ways to point the code at wherever the
data actually lives on your machine.

#### Dataset configuration (no hardcoded personal paths)

The dataset root is resolved in this priority order, so the same code works
on your laptop, a shared server, and a Kaggle/Colab session without editing a
single line:

1. **`--data` on the command line** — always wins if given:
   ```bash
   python -m pedsafe.detection.dataset --verify --data data/raw/UCF-Crime
   python -m pedsafe.detection.train   --data data/raw/UCF-Crime --epochs 15
   ```
2. **`detection.dataset_root` in a config file**, passed with `--config`:
   ```yaml
   # my_local.yaml — keep this OUT of version control if it has a personal path
   detection:
     dataset_root: /mnt/bigdisk/UCF-Crime
   ```
   ```bash
   python -m pedsafe.detection.train --config my_local.yaml --epochs 15
   ```
3. **Neither given** → a clear error telling you to supply one of the above.
   The shipped `configs/default.yaml` leaves `dataset_root: null` on purpose,
   so nobody's personal path is committed to the repo.

No file in this project hardcodes a dataset path. `configs/default.yaml` is
safe to commit as-is; put your real path in your own config file or pass
`--data` each time.

#### Verify before you train

Checks the data is actually usable **without touching torch, a model, or a
GPU** — it only reads directory names and video headers, so it runs on any
machine in seconds to a couple of minutes depending on dataset size:

```bash
python -m pedsafe.detection.dataset --verify --data data/raw/UCF-Crime
```

or, using a config file instead of `--data`:

```bash
python -m pedsafe.detection.dataset --verify --config my_local.yaml
```

It reports:

- whether the dataset root exists and is a directory
- how many classes were found, and any unrecognised folder names (skipped,
  not silently absorbed into another class)
- total usable videos, and a per-class breakdown
- corrupt / unreadable files (OpenCV cannot open them, or they decode to zero
  frames) — listed by path
- files shorter than the minimum clip length (`--min-frames`, default 16) —
  listed by path with their frame count
- that the train/val/test split is performed **by original video**
  (`split_by_video`), with the resulting counts, and an explicit pass/fail
  check that no video path appears in more than one split — this is the
  single most important check to run before spending any GPU time (see §6.1)

Optional flags: `--classes Assault Fighting Normal` to restrict to a subset,
`--min-frames N` to change the short-video cutoff, `--json report.json` to
also save the report as JSON. Exit code is `0` if at least one usable video
was found, `1` otherwise, so it can be used in a script or CI check.

This command produces **no numbers about model accuracy** — it only confirms
the data is structured correctly. No detection results, risk scores, or
training runs come from it.

### 5.2 Train

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pedsafe.detection.train --data data/raw/UCF_Crime --epochs 15
python -m pedsafe.detection.evaluate --checkpoint outputs/models/best.pt \
                                     --splits outputs/models/splits.json
```

On Colab or Kaggle use `notebooks/train_ucf_crime.ipynb`, which handles mounting
the dataset and picking a batch size for the GPU you were given.

Start small to prove the loop works before committing hours:

```bash
python -m pedsafe.detection.train --data data/raw/UCF_Crime --epochs 2 \
    --classes Assault Fighting Robbery Normal
```

If the Kinetics weights cannot be downloaded (offline machine, blocked proxy),
you will get a message explaining the two options. `--no-pretrained` trains
from scratch so the pipeline can be verified — but expect far worse results,
and use it as a deliberate transfer-learning ablation rather than as your final
model.

### 5.3 Run the detector and route on its output

```bash
python -m pedsafe.cli network --save configs/network.json
# write configs/cameras.json mapping each camera to its footage — see below
python -m pedsafe.detection.infer --checkpoint outputs/models/best.pt \
       --registry configs/cameras.json --out outputs/detections.json
python -m pedsafe.cli route --network configs/network.json \
       --detections outputs/detections.json --html outputs/routes/real.html
```

`configs/cameras.json` is the one place video meets geography:

```json
[{"camera_id": "cam_01", "node_id": "N0503", "name": "Bridge Lane",
  "sources": ["data/raw/UCF_Crime/Assault"]}]
```

It is a hand-written file on purpose. UCF-Crime videos have no true
coordinates, so assigning them is a **modelling assumption**, and it belongs
somewhere a reader can see it rather than buried in code.

---

## 5A. Baselines: Random Forest and DBSCAN

R3D-18 is expensive to train (hours of GPU time) and motion-aware. Comparing
it against much cheaper baselines is worth doing for the same reason §7
compares the risk model against a persistence baseline: *"if the full model
cannot beat that, its complexity is not earning its keep."* Two baselines are
implemented here, and neither replaces anything already in the pipeline —
both run alongside R3D-18 / the Gaussian risk field and produce directly
comparable numbers.

### 5A.1 Random Forest — a detection baseline on PRE-EXTRACTED features

Random Forest cannot consume raw video; it needs a fixed-length numeric
vector per video. Several Kaggle mirrors of UCF-Crime ship pre-extracted
features for exactly this purpose — usually **Inception** (2D, appearance
only) and **C3D** (3D, includes motion). Two **separate** Random Forests are
trained, one per feature type, and their results are never averaged or
combined — keeping them separate is what makes the comparison meaningful. If
Inception performs nearly as well as C3D, that's evidence the classifier is
mostly reading scene appearance rather than motion, which is worth stating
plainly.

Random Forest reuses the *exact same* `split_by_video` split as R3D-18 (same
video root, same seed), so the two models are evaluated on identical held-out
test videos.

**Step 1 — verify the feature files actually match your videos, before training:**

```bash
python -m pedsafe.detection.feature_loader --verify \
    --data data/raw/UCF-Crime \
    --inception-root data/raw/features/inception \
    --c3d-root data/raw/features/c3d
```

This reports match rate, unmatched videos/features, and any feature-dimension
inconsistency within a class — no torch, no GPU, no training. Feature files
across mirrors vary in format (`.npy`, `.txt`, `.mat`) and naming relative to
the raw videos; the loader matches loosely by normalised video id and tells
you the match rate rather than assuming it's 100%.

**Step 2 — train and evaluate both baselines:**

```bash
python -m pedsafe.detection.random_forest \
    --data data/raw/UCF-Crime \
    --inception-root data/raw/features/inception \
    --c3d-root data/raw/features/c3d \
    --out outputs/models/random_forest
```

Runs on CPU in minutes. Reports the same metric family as
`detection/evaluate.py` (per-class precision/recall, macro-F1, confusion
matrix, crime-vs-Normal binary view) so the two are directly comparable, plus
a headline Inception-vs-C3D line at the end.

### 5A.2 DBSCAN — two unrelated clustering jobs, not one

DBSCAN appears in two places that share nothing but the algorithm name:

**Spatial hotspot clustering** (`pedsafe/risk/clustering.py`) — clusters
*camera locations*, alongside the existing Gaussian-kernel risk field, as a
second, comparable spatial risk-mapping method. The Gaussian approach
(`RiskField`) remains the system default and the only one routing/the
frontend use unless asked for the other. `DBSCANRiskField` implements the
identical query interface (`risk_at`, `edge_risk`, `stats`, `hotspots`) so
the two can be evaluated side by side:

```python
from pedsafe.network.graph import build_virtual_network
from pedsafe.risk.simulate import simulate_detections
from pedsafe.risk.scoring import build_risk_field
from pedsafe.risk.clustering import build_dbscan_risk_field, compare_risk_fields
from pedsafe.config import Config

cfg = Config()
net = build_virtual_network(cfg.network)
dets = simulate_detections(net)  # or real Detection objects from infer.py

gaussian = build_risk_field(net, dets, cfg=cfg.risk)
dbscan = build_dbscan_risk_field(net, dets, risk_cfg=cfg.risk, clustering_cfg=cfg.clustering)

print(compare_risk_fields(gaussian, dbscan))
```

A cluster of several nearby risky cameras is now reasoned about as one
hotspot region; an isolated risky camera with no risky neighbours becomes a
"cluster of one" — **never silently dropped as noise**, since that would
under-report danger.

**Feature-space clustering** (`pedsafe/detection/anomaly_clustering.py`) —
clusters *video feature vectors* (the same Inception/C3D features Random
Forest uses), completely unsupervised. Labels are only used afterwards, to
report cluster composition — never fed into the clustering itself. DBSCAN's
"noise" points (videos that don't fit densely into any group) are reported as
candidate anomalies:

```bash
python -m pedsafe.detection.anomaly_clustering \
    --data data/raw/UCF-Crime \
    --features data/raw/features/inception --feature-type inception
```

High-dimensional Inception/C3D vectors (2048–4096 dims) make raw-space DBSCAN
meaningless — distances between almost all points concentrate to the same
value. StandardScaler + PCA (`clustering.feature_pca_components`, default 50)
runs first for this reason; explained variance retained is reported so the
tradeoff is visible.

### 5A.3 Status

Both are new modules, wired into `pedsafe/config.py` (`random_forest` and
`clustering` sections) and tested against synthetic fixtures during
development, but **not yet run against the real UCF-Crime dataset or its
real feature files** — that happens once you run the verify/train commands
above against your own data.

---

## 6. Two things about UCF-Crime that will bite you

### 6.1 Split by video, never by clip

If you cut videos into clips and then shuffle the clips into train/test,
near-identical clips from the same video land on both sides. The model learns
to recognise the *video*, not the crime, and your test accuracy will be
enormous and completely fake.

`split_by_video()` splits the video list first and generates clips afterwards.
There is no way to use this module and get it wrong.

### 6.2 The labels are weak, and you must say so

UCF-Crime videos are **untrimmed**. A 12-minute "Robbery" video is labelled
Robbery, but the robbery may last 8 seconds. Give every clip its parent
video's label and most "Robbery" clips are actually empty corridors.

Three honest responses:

1. **Accept the noise** (the default). Mislabelled clips resemble Normal clips
   and are spread across every anomaly class, so their gradients partly cancel.
   You get a working model with depressed per-class accuracy.
2. **Bias sampling toward the middle** (`--center-bias 0.25`). Not principled,
   but annotators tend to start recording before an incident and stop after
   it, so the incident sits nearer the middle.
3. **Multiple-instance learning** — the correct answer, from the original
   UCF-Crime paper (Sultani et al., CVPR 2018). Treat each video as a *bag* of
   clips and train so the maximum score over an anomaly video's clips exceeds
   that of any normal video. The interface is sketched in
   `dataset.py::MILBagSampler`.

Whichever you choose, **state it in the report**. This is the single biggest
limitation of any straightforward UCF-Crime classifier, and an examiner who
knows the dataset will ask.

---

## 7. Evaluation

`python experiments/baseline/run_evaluation.py` writes everything the report needs to
`outputs/evaluation/`.

**Detection** (`pedsafe.detection.evaluate`) — per-class precision/recall,
macro-F1, confusion matrix, and a crime-vs-Normal binary view. Video-level
results are the ones to report; clip-level are context (see §6.2). Accuracy is
a footnote: with this imbalance, a model that predicts Normal for everything
scores well on accuracy and detects nothing.

**Risk model** — *not* silhouette score. Silhouette measures how tightly points
cluster in space; it says nothing about whether the scores predict anything,
and you can get a beautiful silhouette from clustering noise. Instead the risk
field is trained on the earlier part of the detection stream and tested against
crimes in a held-out later period:

- **AUC** — pick a camera that saw crime in the holdout and one that did not;
  how often does the model rank the first higher? 0.5 is a coin flip.
- **PAI** (Predictive Accuracy Index) — the crime-forecasting standard:
  `crime captured / area flagged`. Flag the riskiest 10% of street length; if
  40% of future crime happens there, PAI = 4. A PAI of 1 is random.
- **A persistence baseline** is always reported alongside: raw incident counts
  with no severity weighting, no decay, no spatial spreading. If the full model
  cannot beat that, its complexity is not earning its keep — and the framework
  is built to reveal that rather than hide it.

**Routing** — many origin/destination pairs, reporting the *distribution* not
just the mean, plus how often no safer route exists at all. A system that helps
on 65% of journeys and does nothing on the rest is useful, but must be
described as that rather than as an average.

---

## 7A. Switching between the legacy and uncertainty-aware paths

Two risk engines sit behind the same router, API and web app. The router's
cost (`L × (1 + λ·risk)`) and the Dijkstra core are identical in both.

| | `legacy` (default) | `network` |
|---|---|---|
| Camera risk | `compute_camera_risks`: confidence × severity × decay | `compute_camera_posteriors`: Dirichlet posterior over the true class |
| Spread | Euclidean Gaussian, constant 0.08 where unobserved | Walking-distance kernel (500 m); unobserved = shared Beta(0.8, 9.2) background |
| Per street | mean risk | mean μ, std σ, `observed` flag, evidence age |
| Live mode | full rebuild every `--refresh` s | incremental: one camera's footprint per clip |

**Switch.** Pick one; nothing else changes.

```
# config (YAML or a city bundle's config)
uncertainty:
  engine: network            # legacy | network
  background: uniform        # uniform | coverage_weighted  (see below)

# server / live
python app/serve.py --city data/cities/bengaluru.json --engine network [--live]

# Python
from pedsafe.risk.scoring import build_field_for_config   # follows config.uncertainty.engine
from pedsafe.risk.scoring import build_risk_field          # always legacy (baseline)
from pedsafe.risk.scoring import build_network_risk_field  # always network
```

Risk-averse routing (`kappa_sigma > 0`, Yen candidates, CVaR) needs the
network engine; the legacy field has no σ and the router refuses with a
`TypeError`.

**Live clips.** With `--live` (or `--stream`) and `--engine network`, a camera
pushes one result and the map updates synchronously:

```
curl -X POST localhost:8000/api/live/clip -H 'Content-Type: application/json' \
     -d '{"camera_id": "bcam_0008", "probs": {"Robbery": 0.81, "Normal": 0.19}}'
# example response: {"mode": "incremental", "latency_ms": 5.9, "edges_updated": 233,
#                    "version": 42, "detection": {...}, ...}
```

`probs` must be a softmax vector (sum 1 ± 0.02; logits are rejected), classes
must be known to the sensor model, and `timestamp` (optional, engine clock)
may not be > 300 s ahead or older than the window. Non-HTTP producers (an
MQTT/Kafka consumer thread) use `pedsafe.live.QueueSource.publish(det)`,
drained every engine tick (0.5 s). With the legacy engine the clip waits for
the next scheduled rebuild.

**Measured latency** (Bengaluru: 25,172 edges, 921 cameras, 160 with evidence;
a 1-core Xeon @ 2.1 GHz sandbox — your hardware will differ):

| Operation | Time |
|---|---|
| One camera's update inside the engine | 5.9 ms median, 10.5 ms p95 |
| `POST /api/live/clip` round trip (in-process client, no network) | 7.5 ms median, 54 ms max |
| Full revaluation (all cameras, kernels cached) | 0.26 s |
| Cold full build | ~0.7 s |

The target was < 2 s per camera. `tests/test_live_incremental.py` asserts it
on Bengaluru (skipped if `data/cities/bengaluru.json` is absent).

**Full revaluations.** Count discounting shrinks every camera's evidence as
time passes, not only cameras with new clips. Between revaluations, cameras
without new clips keep the discount of the last revaluation; one runs when
that discount would have moved counts by more than `revalue_drift_tol`
(5 %: every 12.4 h at the 7-day half-life). κ (saturation) is re-resolved
only then, so one camera's update never rescales the whole city.

**What "observed" means.** A street is observed when cameras that *have
evidence in the window* cover it with kernel coverage ≥ 0.10 (about 320 m of
walking distance from one camera). An installed camera with no clips does not
count. When a camera's last clip expires, its posterior is exactly the prior
again and its streets go back to unobserved. The legacy engine's coverage
counts every installed camera; that baseline behaviour is unchanged.

**Background: `uniform` vs `coverage_weighted` (open decision).** Both give
exactly the shared background `u_s` on an uncovered street. They differ on
observed ones. `uniform` is the specified formula
`r = 1 − (1 − u_s) Π(1 − r_c k)`; it adds the background's full variance to
every street. On Bengaluru it gives observed streets a median σ of 0.080
against 0.084 for unobserved ones. A well-watched quiet street therefore
looks about as uncertain as an unwatched one, so the `κσ` term cannot steer
away from unknown streets. `coverage_weighted` scales `u_s` by
`(1 − coverage)`, so evidence replaces the background where it exists (tested
in `test_coverage_weighted_background_makes_observed_quiet_streets_certain`).
The default stays `uniform` because it is the formula that was specified.

**Freshness.** Route responses carry `field_status` (`as_of` = when the
served map was last updated, `stale`, `reasons`). A failed update keeps the
previous map and the next tick resyncs from the posterior store. A
disconnected stream or a stopped engine also sets `stale`. The narrative and
the web app then say "Risk map is STALE — last updated …".

**Known limits of the network path.**
- Routes are still chosen on the mean. Unknown streets are valued at the
  background mean (0.08), so the router can prefer them over observed
  moderate streets. On one Bengaluru route checked, the recommendation was 60 %
  unobserved against 11 % for the shortest route. The UI caveats the
  "risk removed" figure, but the cost is unchanged.
- The prior share of Normal (0.95) and the transfer of the UCF-Crime
  confusion matrix to real CCTV are assumptions (see UPDATES.md).
- Hotspot names in explanations still use straight-line geometry.

---

## 8. Limitations to put in the report

State these yourself. They are much weaker coming from an examiner.

1. **The road network is synthetic.** UCF-Crime clips have no coordinates, so
   there is no ground truth linking a video to a street. A synthetic graph is
   the honest choice; drawing invented locations on a real map would dress a
   fiction as fact. `network/graph.py::from_osmnx` shows the swap to real
   OpenStreetMap data once real camera coordinates exist.
2. **Weak labels** (§6.2).
3. **Severity weights are expert judgement**, not measurement. They are
   declared with rationale in `taxonomy.py` so a reader can disagree with a
   specific number and re-run. `Arrest` is the most contestable: an arrest is a
   police *response*, evidence both that crime happens here and that the area
   is policed.
4. **Risk is relative, not absolute** (§3.3).
5. **Detector errors propagate.** False positives cause pointless detours and
   erode trust; false negatives route people into danger. The binary
   crime-vs-Normal metrics quantify both.
6. **Not validated on real deployment.** No real cameras, no real pedestrians,
   no measured safety outcome. The evaluation shows the system behaves as
   designed, not that it makes anyone safer in the field.
7. **Fairness is unexamined.** A system that routes people away from areas
   flagged by crime detection can reinforce existing patterns of surveillance
   and avoidance. Camera placement is not neutral, and neither is the resulting
   risk map. This deserves a paragraph.

---

## 9. Layout

Reorganised in October 2026 into a research layout. The `pedsafe/` package did
not move, so every `python -m pedsafe...` command still works.

```
pedsafe/                      repository root
├── pedsafe/                  the Python package (all algorithms)
│   ├── detection/            R3D-18, datasets, training, calibration, inference, anomaly gate
│   ├── risk/                 camera risk, risk fields, posteriors, Hawkes, DBSCAN
│   ├── routing/              Dijkstra, Pareto, recommender, explanation, robust routing
│   ├── network/  geo/        road graph; OSM, cameras, geocoding, city bundles
│   ├── api/  live/  viz/     FastAPI server and safety helpers; live mode; map rendering
│   └── evaluation/           risk, routing, uncertainty and novelty (C1–C6) evaluations
├── app/
│   ├── serve.py              start the map app
│   └── webapp/               the Leaflet front end
├── experiments/
│   ├── e1_error_propagation/ NEW paper experiment: detector errors -> route decisions
│   ├── model_comparison/     nine-model accuracy / ROC comparison
│   ├── novelty/              C1–C6 and uncertainty experiment runners
│   └── baseline/             end-to-end demo and the original evaluation suite
├── paper/                    IEEE conference draft (LaTeX), figures and tables
├── docs/
│   ├── research/             RESEARCH_GAP.md, NOVELTY.md, UPDATES.md, RESEARCH_2026.md
│   ├── guides/               LIVE_MODE, REAL_WORLD_SETUP, RUN_IN_VSCODE, SAFETY_FEATURES
│   └── screenshots/
├── tools/                    build_city.py, audit_research_readiness.py
├── configs/  data/  outputs/  notebooks/  tests/
└── archive/patches/          old diff, kept for reference
```

| Old path | New path |
| --- | --- |
| `scripts/serve.py` | `app/serve.py` |
| `webapp/` | `app/webapp/` |
| `scripts/run_evaluation.py`, `demo_end_to_end.py` | `experiments/baseline/` |
| `scripts/run_novelty_experiments.py`, `run_uncertainty_experiments.py` | `experiments/novelty/` |
| `scripts/build_city.py`, `audit_research_readiness.py` | `tools/` |
| `model_comparison/` | `experiments/model_comparison/` |
| `*.md` guides and research notes | `docs/guides/`, `docs/research/` |
| `patches/` | `archive/patches/` |

---

## 10. Suggested report structure

1. Introduction & problem statement
2. Related work — UCF-Crime (Sultani et al. 2018), 3D CNNs (Tran et al. 2015,
   Hara et al. 2018), risk-aware routing
3. System architecture — the diagram in §1, expanded
4. Detection — 3D-CNN choice, transfer learning, weak-label handling (§6.2)
5. Risk model — the three questions in `risk/scoring.py`, the severity rubric,
   the unobserved-area prior (§3.2)
6. Routing — the cost function and why not a weighted average (§3.1); Dijkstra
   correctness; the α↔λ mapping; the Pareto frontier
7. Explanation — objective 4, with a worked example from the HTML map
8. Evaluation — §7, with the persistence baseline and the distribution, not
   just the mean
9. Limitations — §8, in your own words
10. Future work — MIL training, real OSM network, temporal risk patterns
    (risk by hour of day), fairness audit

---

Built for the "intelligent pedestrian routing system" project.
Every design decision is documented in the module docstring where it applies —
those are written to be read, not skipped.
