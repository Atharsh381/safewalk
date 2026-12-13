# PedSafe — research-gap updates

This document maps each code change to the research gaps in
`PedSafe_Full_Research_Report.pdf` (Sections 3, 8, 11 and 15). The earlier
`PedSafe_2026_Gap_Analysis_and_Novelty.pdf` has the same code-change table.

**Status in one line:** the code for gaps N1–N7 is written and unit-tested
(141 tests pass after the live-update work; 117 before it). **No experiment has been run on real data.** Every number
the code has produced so far comes from simulated or fabricated inputs and
must not be reported.

---

## 0. Read first: what still blocks any research claim

Run the audit script:

```
python tools/audit_research_readiness.py
```

On the shipped archive it reports 5 BLOCKERs. They match Section 3 of the
report. Code cannot fix them; they need retraining and real data.

| Blocker | What to do |
|---|---|
| Detections span 0.06 days against a 7-day half-life, so decay/discounting is inactive | Generate detections over weeks (benchmark does this), or state that freshness was not tested |
| Video-to-camera mapping is assigned, not measured | Treat Bengaluru as a demo map only; evaluate on the semi-synthetic benchmark (N6) |
| 55 videos come from a `Withheld` folder | Find their true labels and source before using them |
| Risk evaluation (AUC 0.825, PAI) is circular | Replace with `experiments/novelty/run_uncertainty_experiments.py` on real incidents |
| 8-class result (macro-F1 0.564) is not reproducible; shipped checkpoint reaches 0.263 | Retrain, keep `best.pt` + `splits.json`, re-run `evaluate.py` |

Warnings also listed: no detection has a probability vector yet (re-run
inference); the false-alarm rate rests on 8 Normal test videos; the Random
Forest reports use classes (Arson, Assault, Burglary, …) that the 8-class
detector does not have.

---

## 1. Changes by gap

### Gap 1 — classifier uncertainty is not carried into location risk (N1, N3)

| File | Change |
|---|---|
| `risk/scoring.py` | `Detection.probs` (optional class-probability vector). Old files still load; `to_dict` omits it when absent. |
| `detection/infer.py` | Keeps the full softmax vector per window (also for below-threshold rows). New `temperature` argument and `--calibration` flag. |
| `detection/calibration.py` (new) | Temperature scaling (NLL, bounded search), ECE, Brier, Dirichlet-smoothed confusion matrix, `CalibrationArtifact` JSON. **Refuses to fit on a split named "test".** |
| `detection/evaluate.py` | `collect_logits`, `fit_calibration`; CLI `--calibrate --split val` and `--clip-bank --split test`. |
| `risk/posterior.py` (new) | `SensorModel` (Bayes-inverts the confusion matrix with a deployment prior), `compute_camera_posteriors` (Dirichlet posterior with age-discounted counts), closed-form mean/variance, adapter back to `CameraRisk`. Legacy `compute_camera_risks` kept as the baseline. |

### Gap 2 — pedestrian routing ignores uncertainty and route-level variance (N2, N4)

| File | Change |
|---|---|
| `risk/network_field.py` (new) | `NetworkRiskField` (subclass of `RiskField`): joint scenario sampling so edges near one camera share its uncertain risk; wide Beta background replaces the constant 0.08; `edge_std`, `route_risk_summary` (mean, std, std-if-independent, CVaR, q10/q90, evidence age, weakly observed share). |
| `routing/dijkstra.py` | `kappa_sigma` (cost = L(1 + λ(μ + κσ)), still exact and length-additive), `banned_edges`/`banned_nodes`. Default behaviour unchanged. |
| `routing/robust.py` (new) | Yen's k-shortest loopless paths (no networkx), α×κ candidate grid, 3-objective Pareto filter, lowest-CVaR-within-detour. CVaR selection is a **heuristic**, stated as such. |
| `routing/explain.py` | "How certain this is" section: exposure range, CVaR, overlap warning, evidence age, weakly observed share. |

### Gap 3 — risk is a snapshot, not a forecast at arrival time

Only the freshness part (N3, count discounting) is implemented, as the
report recommends. Arrival-time forecasting is left as future work.

### Gap 4 — propagation ignores the walking network (N5, ablation only)

| File | Change |
|---|---|
| `network/graph.py` | `bounded_dijkstra`, `multi_source_dijkstra` (500 m cutoff). |
| `risk/network_field.py` | `distance="network"` (walking distance) or `"euclidean"` (legacy geometry, for the ablation). Tested: the network kernel does not leak risk across an unconnected gap; the Euclidean one does. |

### Gap 5 — no honest protocol joining video and real incidents (N6, N7)

| File | Change |
|---|---|
| `geo/benchmark.py` (new) | Cameras at real intersections; real incidents give where/when/what; held-out test clips of the matching class give the evidence. Time split (evidence from earlier incidents, scoring on later). Controls: `shuffle_evidence`, `degrade_temperature`, `label_noise`. Every saved file carries the `SIMULATED COUPLING` banner. `ClipBank` refuses train/val clips. |
| `evaluation/uncertainty_eval.py` (new) | H1 Brier/ECE/**AUC**; realised severity-weighted exposure per km; interval coverage with a scale fitted on separate OD pairs; Wilcoxon, rank-biserial, bootstrap CI, Holm. |
| `experiments/novelty/run_uncertainty_experiments.py` (new) | Runs everything across seeds, with baselines, ablations and controls. `--smoke` mode for pipeline checks only. |

### Live mode (new)

See `LIVE_MODE.md`. New package `pedsafe/live/` (replay source, live-stream
source, engine with simulated clock, rolling window, off-thread rebuilds and
alerts), three `/api/live/*` endpoints, a live panel in the web app, and
`--live` / `--stream` flags on `app/serve.py`. 11 tests in
`tests/test_live.py`; also checked in a headless browser.

### Other

- `config.py` / `configs/default.yaml`: new `uncertainty:` section (all off by default).
- `requirements.txt`: SciPy is now required, not optional.
- `tests/test_uncertainty.py` (new, 29 tests).
- `tests/test_api.py`, `tests/test_geo.py`: fixed 2 pre-existing pytest collection errors (a decorator named `test`).
- `tools/audit_research_readiness.py` (new): checks for the Section 3 blockers.

### Live updates and honest unknowns (Problems A and B)

| File | Change |
|---|---|
| `risk/posterior.py` | `IncrementalPosteriors`: per-camera running sums, valued at one shared time t_v. An append or an expiry touches one camera (O(n_classes + log N)). A camera whose last clip expires is exactly alpha0 again. Equal to the batch posterior after `revalue` (tested to 1e-10). `sensor_from_config`. |
| `risk/network_field.py` | `KernelCache` (geometry computed once per camera). Per-camera random streams. Copy-on-write `with_camera_updates`, which recomputes only the changed cameras' footprints. Per-edge `observed` flag, `edge_info`, `unobserved_stretches`, `background_interval`. `background="coverage_weighted"` option. |
| `risk/scoring.py` | Lazy re-exports of the new API (no circular import); `build_field_for_config`. Legacy code unchanged. |
| `live/engine.py` | `engine="network"`: incremental ticks, `ingest()`, drift-triggered full revaluation, `field_status()` (as_of, stale, reasons). A failed update keeps the previous map. |
| `live/sources.py` | `QueueSource`. The stream reader uses the shared conversion. |
| `detection/infer.py` | `detection_from_probs`: the one crime-vs-Normal rule, used by offline inference, streams and the HTTP hook. |
| `api/server.py` | `POST /api/live/clip`. Overlay segments gain `observed`, `mu`, `sigma`, `coverage`, `evidence_age_days`. Routes gain `field_status`, `unobserved_stretches`, `display_band`, `risk_known`, `risk_interval`. All additive. |
| `routing/explain.py` | The unobserved share is always stated. Each uncovered stretch is described as "risk is UNKNOWN, shown as wide interval". A route at least 50% unobserved shows UNKNOWN instead of a band. A STALE line appears when live updates fail. |
| `app/webapp/index.html` | "No data" dotted style in all three map engines; fainter strokes for larger σ; UNKNOWN route card; caveat under "risk removed"; STALE banner; engine and freshness in the live panel. |
| `config.py` | `engine`, `background`, `observed_coverage_threshold`, `revalue_drift_tol`, `stale_after_s`, `unknown_route_share`. Defaults keep the old behaviour. |
| `tests/test_live_incremental.py` | 24 tests: (a)-(d), the counterexamples to (a), fallback, stream-down, API, equivalence, latency, and subdivision invariance of the new cost (a spec-1 gap). |

Behaviour that changed:
- The Monte Carlo draws differ from the previous `NetworkRiskField` (per-camera streams); the distribution is the same.
- An edge observed only through several weak cameras now reports an evidence age (before: none).
- The legacy narrative always includes an "Unobserved share" line.
- The weakly-observed line moved from "How certain this is" to "Worth knowing", so it is not stated twice.

Open decision: `uncertainty.background` (README §7A).

---

## 2. Finding from the smoke run: H1 needed a stronger baseline

In smoke mode the posterior's crime probability was nearly the same for
every camera (0.062–0.070). Its Brier score beat raw confidence, but a
**constant** predictor equal to the fit-period base rate beat it too, and
raw confidence had higher AUC. So the H1 "improvement" was base-rate
calibration, not camera-specific evidence.

The protocol now reports, for H1: the posterior, raw confidence, **a
constant base-rate baseline**, and **AUC** (0.5 for a constant). H1 should
only be claimed if the posterior beats the constant on Brier/ECE **and**
keeps useful AUC.

Smoke data is fabricated, so this says nothing about real performance. It
does suggest two things to test on real data: the sensitivity to
`prior_normal_share` and `prior_strength`, and whether the classifier is
accurate enough for its evidence to survive the Bayes inversion at a low
crime base rate.

---

## 3. Run order

```
# 1. Retrain the detector; keep best.pt and splits.json
python -m pedsafe.detection.train --data <UCF root> --out outputs/models/run_8class

# 2. Calibrate on VALIDATION
python -m pedsafe.detection.evaluate --checkpoint outputs/models/run_8class/best.pt \
    --splits outputs/models/run_8class/splits.json --split val --calibrate

# 3. Clip bank from TEST, with that temperature
python -m pedsafe.detection.evaluate --checkpoint outputs/models/run_8class/best.pt \
    --splits outputs/models/run_8class/splits.json --split test --clip-bank \
    --calibration outputs/evaluation/calibration.json

# 4. Build a walking network for the incident city (Chicago / NYC / UK)
python tools/build_city.py ...

# 5. Experiments (column names depend on the publisher)
python experiments/novelty/run_uncertainty_experiments.py --network <net.json> \
    --incidents <incidents.csv> --clip-bank outputs/evaluation/clip_bank_test.json \
    --calibration outputs/evaluation/calibration.json \
    --t-start 2025-01-01 --t-split 2025-04-01 --t-end 2025-05-01
```

The dates above are placeholders. Pick them from the data you download.
Check `tools/build_city.py --help` for its exact arguments; I did not
change that script.

---

## 4. Known limitations of this implementation

- **Not run on real data.** Real-mode paths in the runner, the calibration
  CLI and the clip-bank CLI have not been executed (no weights or UCF videos
  in the archive). Expect small fixes on first real run.
- `prior_normal_share = 0.95` is a placeholder assumption.
- The confusion matrix is measured on UCF-Crime validation clips; transfer
  to real CCTV footage is assumed, not shown.
- Explanation helpers inherited from `RiskField` still name hotspots using
  straight-line geometry; routing itself uses the network field.
- Interval coverage needs a unit conversion (risk-metres → incidents),
  fitted on half the OD pairs of the same period. State this in the paper,
  or fit the scale on an earlier period.
- The runner reuses `routing_eval.sample_pairs` (minimum separation 800 m),
  not the report's distance-stratified 0.8–3 km design. Add stratification
  before the final runs.
- The clip bank does not keep per-clip video ids.
- Novelty is unverified: run the database searches in Section 14 of the
  report before claiming any item is new.

---

## 5. Novelty extensions C1–C6 (Oct 2026)

Implemented and tested (24 new tests, 165 total); not run on real data. Full
description, run order, findings and claim boundaries: [`NOVELTY.md`](NOVELTY.md).

| File | Change |
|---|---|
| `risk/field_variants.py` (new) | `rebackground` (zero / constant / wide / **empirical**), `decorrelate`, `CameraPresenceField`, `retemper_*` |
| `risk/soft_hawkes.py` (new) | Network Hawkes simulator, detector observation model, `MarkModel` (fired-subset Platt LR), mixture EM with shrinkage, forecasts |
| `evaluation/decision_ablation.py` (new) | C1 factorial ablation, map/route metrics, oracle-mix and prior sweeps |
| `evaluation/hawkes_eval.py` (new) | C2 simulation study and real-incident study |
| `evaluation/equity_audit.py` (new) | C3 burden, Gini, concentration index, layouts |
| `evaluation/voi.py` (new) | C4 regression-EVPI selection and outage robustness |
| `evaluation/conformal.py` (new) | C6 split and adaptive route-level conformal |
| `geo/release.py` (new) | C5 release package, manifest, datasheet |
| `evaluation/smoke.py` (new) | Labelled fabricators for pipeline checks |
| `experiments/novelty/run_novelty_experiments.py` (new) | One runner, `--smoke`, `--quick`, `--only` |
| `geo/benchmark.py` | `build_benchmark(..., cameras=None)` (default unchanged) |
| `detection/evaluate.py` | `--calibrate` also writes `val_logits.npz` (needed by C2) |

Finding to act on: the fixed background (absolute 0.08) and camera risk
(relative index) are on different scales; see NOVELTY.md F2. The existing
`uncertainty.background` defaults are unchanged; the `empirical` option is
available through `risk.field_variants.rebackground`.
