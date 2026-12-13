# PedSafe novelty extensions (C1–C6)

> **Status, in one line.** Six contributions from
> `PedSafe — Ranked Novel Contributions Checked Against Prior Work` are
> implemented, unit-tested (24 new tests; 165 in total pass) and run end-to-end
> in smoke mode. **None has been run on real data.** Every number produced so
> far comes from fabricated inputs and must not appear in a paper, slide or
> abstract. Code cannot get a paper accepted; what it can do is make the
> claims testable. The blockers listed by `tools/audit_research_readiness.py`
> (reproducible detector, real incidents, …) still apply.

---

## 1. What was added, and where

| # | Contribution | Code | Output |
|---|---|---|---|
| C1 | Decision-level ablation: evidence handling × uncertainty structure × unobserved prior, scored on later real incidents; classifier-quality break-even sweep; deployment-prior misspecification sweep; shuffled-evidence control | `pedsafe/evaluation/decision_ablation.py`, `pedsafe/risk/field_variants.py` | `c1_ablation.json`, `c1_table.csv`, `c1_factor_effects.png`, `c1_classifier_break_even.png` |
| C2 | Soft-event network Hawkes: real-vs-false mixture in which the classifier enters as a calibrated **mark likelihood ratio** | `pedsafe/risk/soft_hawkes.py`, `pedsafe/evaluation/hawkes_eval.py` | `c2_hawkes.json`, `c2_parameter_error.png` |
| C3 | Coverage-bias / equity audit: avoidance burden by area vs camera density and area indicators, deployed vs uniform layout | `pedsafe/evaluation/equity_audit.py` | `c3_equity.json` |
| C4 | Value-of-information camera prioritisation (regression EVPI on the joint Monte Carlo) and camera-outage robustness | `pedsafe/evaluation/voi.py` | `c4_voi.json`, `c4_voi_and_outage.png` |
| C5 | Benchmark release package: clip IDs (no video), incidents, cameras, SHA-256 manifest, pre-filled datasheet | `pedsafe/geo/release.py` | `benchmark_release/` |
| C6 | Route-level split and adaptive conformal intervals, rolling origin | `pedsafe/evaluation/conformal.py` | `c6_conformal.json` |

Supporting: `pedsafe/evaluation/smoke.py` (clearly labelled fabricators),
`experiments/novelty/run_novelty_experiments.py` (one runner for all six),
`tests/test_novelty.py`.

Changes to existing files (all backwards-compatible; defaults unchanged):
`geo/benchmark.py` (`build_benchmark(..., cameras=None)`),
`detection/evaluate.py` (`--calibrate` now also writes `val_logits.npz`).

```bash
python -m pytest -q                                   # 165 tests
python experiments/novelty/run_novelty_experiments.py --smoke --quick   # ~75 s, pipeline check
python experiments/novelty/run_novelty_experiments.py --smoke           # ~4.5 min
python experiments/novelty/run_novelty_experiments.py --smoke --only c2 # one contribution
```

Timings are from a 1-core sandbox on the 144-node virtual grid. On a real
city network (tens of thousands of edges) expect C1 and C4 to take much
longer, because both route many OD pairs per cell; I have **not** measured it.
Start with `--seeds 0 --pairs 30` and scale up.

---

## 2. Run order on real data

```bash
# 1. Retrain; keep best.pt and splits.json (README §5.2, UPDATES.md §3)
python -m pedsafe.detection.train --data <UCF root> --out outputs/models/run_8class

# 2. Calibrate on VALIDATION -> calibration.json AND val_logits.npz
python -m pedsafe.detection.evaluate --checkpoint outputs/models/run_8class/best.pt \
    --splits outputs/models/run_8class/splits.json --split val --calibrate

# 3. Clip bank from TEST at that temperature
python -m pedsafe.detection.evaluate --checkpoint outputs/models/run_8class/best.pt \
    --splits outputs/models/run_8class/splits.json --split test --clip-bank \
    --calibration outputs/evaluation/calibration.json

# 4. Walking network for the incident city (check build_city.py --help)
python tools/build_city.py ...

# 5. All novelty experiments
python experiments/novelty/run_novelty_experiments.py \
    --network outputs/chicago_network.json \
    --incidents data/raw/chicago_incidents.csv \
    --lat-col Latitude --lng-col Longitude --date-col Date --category-col "Primary Type" \
    --clip-bank outputs/evaluation/clip_bank_test.json \
    --calibration outputs/evaluation/calibration.json \
    --val-logits outputs/evaluation/val_logits.npz \
    --t-start 2025-01-01 --t-split 2025-04-01 --t-end 2025-05-01
```

The dates and column names are placeholders: take them from the data you
download. **`--val-logits` matters for C2**: without it the mark model has no
fired-clip calibration, which made the smoke fit collapse (finding F1 below).
For C3 with real geography add `--node-areas` (node_id,area_id),
`--area-indicators` (area_id + numeric columns, e.g. census variables) and,
if you have one, `--audit-cameras` (lat,lng of a real camera layout).

---

## 3. Findings from building and smoke-testing (verify on real data)

These came out of debugging, and they are the kind of thing reviewers value.
Each one is a hypothesis for the real run, not a result.

**F1. Temperature scaling does not calibrate the binary score that reaches
downstream models.** Among *fired* validation clips, the smoke classifier's
temperature-scaled P(crime) = 0.85 meant an empirical crime rate of 0.49, and
the naive likelihood ratio averaged 3.19 under false clips (a valid one
averages 1). Fed into the Hawkes mixture, it made the fit call 98% of false
detections real. A two-parameter Platt map fitted on fired validation clips
fixed it (`MarkModel.from_probs`). Test: `test_platt_mark_model_makes_lr_valid_on_fired_false_clips`.

**F2. The legacy risk scale is internally inconsistent.** Camera risk is a
*relative* index (κ auto-calibrated so the 85th-percentile camera scores
≈0.63), while the unobserved background is an *absolute* 0.08. In smoke,
watched streets averaged ≈0.41 against ≈0.10 for unwatched ones, under both
the `uniform` and `coverage_weighted` formulas, whatever the cameras
recorded. This is the most likely cause of the README §7A observation that a
recommended route was 60% unobserved. The `empirical` background
(`field_variants.empirical_background_beta`) puts the prior on the camera
scale, under an exchangeability assumption you must state (§5).

**F3. At realistic base rates, false alarms swamp the evidence.** With ~1–2%
of camera-windows containing an incident, each smoke camera saw ~2 true crime
clips against ~22 false alarms. Camera posteriors then barely tracked where
incidents happened. A perfect-classifier positive control restored edge-map
AUC to 0.61–0.72, so the pipeline transmits signal when there is some. The C1
**classifier-quality sweep** turns this into a reportable quantity: how good
must the detector be before video evidence beats routing toward cameras?

**F4. Without shrinkage the Hawkes mixture collapses.** With no shrinkage, 9
of 12 mixture fits drove some camera's background rate below 1e-3 (as low as
~1e-13 in one inspected fit); any shrinkage ≥ 1 day prevented it. On clean
data (6 seeds, truth κ = 0.5) mean κ was 0.481 without shrinkage and 0.474 at
the 3-day default, so shrinkage adds about 0.007 of downward bias. It is applied identically to every fit mode, and the
runner reports a sensitivity sweep (1 and 7 days).

**F5. Model-based route intervals under-cover.** Monte Carlo q10–q90 intervals
covered 13–16% of realised route exposures in smoke against a nominal 80%.
Route-level conformal calibration repaired this (83–89%). Decorrelated
(independent) uncertainty covered worse than joint, as expected.

### What smoke did NOT show (do not claim these without real evidence)

* **The proposed reference cell did not reduce realised exposure.** In the
  full smoke run, `confusion_deploy|joint|empirical` walked past 3.64
  incidents/km against 3.57 for the shortest route (Holm p = 1.0), with a
  1.1% mean detour. Its advantage was a lower **false-claim rate** (0.10 vs
  0.34 for "unobserved = safe"). The shuffled-evidence control (3.60) shows
  the smoke evidence has no spatial signal (F3). **Unless real data says
  otherwise, the defensible headline is "honest, calibrated routing
  decisions", not "safer routes".**
* **Hawkes context barely improved event classification**: AUC 0.861 vs 0.843
  for the classifier alone. The gains were in parameter recovery (μ, κ) and
  predictive log-likelihood. At the heavier clutter level the hard-threshold
  fit had *lower* σ error (29 m vs 58 m).
* **Hawkes ranking forecasts (PAI) did not beat simple counts.**
* **The EVPI camera-selection policy did not clearly beat simple
  heuristics.** After the full budget, route SD/km was 108.7 (EVPI) vs 107.1
  (coverage), 106.4 (betweenness) and 113.2 (random). The variance-targeting
  VoI variant was best (105.3), which is what it optimises.

**Do not choose the reference cell after seeing results.** `REFERENCE_CELL`
only labels which cell the paired tests compare against. Report the whole C1
table and the factor main effects.

---

## 4. Claims you can make, if the real results support them

* **C1:** a controlled measurement of how raw vs calibrated vs
  confusion-corrected evidence, joint vs independent uncertainty, and the
  treatment of unobserved streets change risk maps **and the routes chosen on
  them**, on held-out real incidents; plus the classifier-quality break-even
  point. The estimators are prior art; the decision-level measurement is the
  contribution.
* **C2:** a network Hawkes model in which per-event classifier output enters
  the EM as a calibrated mark likelihood ratio, conditioned on the detector
  firing, compared against hard-threshold, confidence-weighted and
  score-free mixture fits on identical detections. Position it explicitly
  against UNHaP (Loison, Staerman & Moreau, AISTATS 2025): a reviewer may call
  it "UNHaP with an informative prior". The answers are that it is spatial on a
  walking network, it uses the detector's own calibrated score, and it needs
  the fired-subset correction (F1).
* **C3:** an *audit* of how camera layout shapes who and where a
  camera-evidence router avoids. Never "fair" or "unbiased" routing.
* **C4:** an application of value-of-information selection to camera-evidence
  routing, with an honest comparison against simple heuristics.
* **C5:** a reproducible stress-test benchmark, framed as such, not as ground
  truth.
* **C6:** route-level (not segment-level) conformal intervals with measured
  coverage under a rolling origin.

### Claims you must not make (from the prior-work PDF, still true)

First to correct classifier confusion, first Hawkes model with uncertain
events, first safety- or camera-aware router, "unobserved ≠ safe" as a new
principle, that PedSafe makes anyone safer or reflects real Bengaluru risk,
any non-reproduced detector accuracy, "fair" routing, or that CCTV deters
crime.

---

## 5. Assumptions and approximations to state in the paper

1. **Simulated coupling.** Incidents are real; video evidence is held-out
   UCF-Crime clips matched *by class only* (the banner on every output).
2. **Mean-field EM (C2).** E-step parent weights use expected reality
   r_j, not the joint posterior over which detections are real. The
   log-likelihood is therefore not guaranteed to increase; convergence is
   judged on parameter change.
3. **Penalised EM (C2).** Gamma–Poisson shrinkage (3 days) makes it MAP, not ML.
4. **Mark likelihood ratio (C2)** — *our derivation; have it checked.*
   LR_i = posterior odds (Platt map on fired validation clips) ÷ prior odds
   that a fired validation clip is a crime. It assumes the validation
   crime-type mix carries over to deployment.
5. **Missed detections (C2)** are not modelled. Report errors against the
   *oracle-labels* fit to isolate the false-positive problem.
6. **Empirical background (C1, C3, C4):** unwatched streets are treated as
   exchangeable with watched ones. If cameras sit at expected hotspots, this
   over-states unwatched risk.
7. **Deployment prior** (`--prior-normal-share`, default 0.95) is an
   assumption. The prior sweep exists for this reason.
8. **Confusion-matrix transfer** from UCF-Crime validation to real CCTV is
   assumed, not shown.
9. **VoI planner (C4)** is risk-neutral (mean exposure), while the router
   picks by CVaR. The policy is adaptive but myopic; the regression EVPI is
   linear and uses in-sample fitted values (slightly optimistic, equally for
   all candidates).
10. **Conformal (C6):** windows are not exchangeable (seasonality), which is why
    rolling-origin and adaptive variants are reported. Each window contains
    many OD pairs, so the adaptive update uses a miscoverage *rate*.
11. **Hawkes PAI** treats cameras as equal-area units; weight by covered street
    length before reporting PAI on a real network.

---

## 6. References introduced by this work — VERIFY BEFORE CITING

I named these from memory while writing the code and **could not verify
them in this session**. Check author lists, titles, venues and years in
Google Scholar or the publisher's site before they go in a bibliography.

| Used for | What I believe the reference is | Status |
|---|---|---|
| Fired-subset mark calibration (C2) | Platt scaling, J. Platt, around 1999, on probabilistic outputs for SVMs | unverified |
| Temperature scaling (existing code) | Guo et al., ICML 2017, on calibration of modern neural networks | unverified |
| Adaptive conformal (C6) | Gibbs & Candès, NeurIPS 2021, "Adaptive Conformal Inference Under Distribution Shift" | unverified |
| Regression EVPI (C4) | Strong, Oakley and co-authors, nonparametric-regression estimation of partial EVPI, *Medical Decision Making*, mid-2010s | unverified; exact title unknown |
| Concentration index (C3) | Wagstaff / van Doorslaer / Kakwani, health-economics literature | unverified; pick the variant your venue expects |
| Datasheet (C5) | Gebru et al., "Datasheets for Datasets" | unverified venue/year |

References already in the prior-work PDF (UNHaP, Mizrahi et al. 2021,
Saerens et al. 2002, Olofsson et al. 2014, Mohler et al. 2011, D'Angelo et al.
2024, Krause et al. 2006, OSRM-CCTV, Piza et al. 2019, …) carry that PDF's
own verification status. Several were "carried over, not re-verified" there.

---

## 7. Before submission: an honest checklist

- [ ] Detector retrained, with `best.pt` + `splits.json` kept; numbers re-run
      with seeds and confidence intervals (README audit blocker).
- [ ] Real incident data (Chicago/NYC open data) downloaded; licence recorded
      in `DATASHEET.md`.
- [ ] `run_novelty_experiments.py` run in **real mode** with ≥5 seeds; the
      full C1 table reported, not selected rows.
- [ ] The prior sweep, shrinkage sweep and shuffled-evidence control reported.
- [ ] The F1 derivation (mark likelihood ratio) checked by someone else.
- [ ] Every reference in §6 verified.
- [ ] Novelty searches from the PDF's "planned but not run" list run in
      Google Scholar / IEEE Xplore / ACM DL.
- [ ] Target venue chosen and its author kit read. IEEE conferences and
      transactions differ in page limits, templates and review criteria. If
      you are weighing journals such as *IEEE Transactions on Intelligent
      Transportation Systems* or *IEEE Access*, check their current scope
      statements yourself; I have not checked them for this work.
- [ ] Limitations section written from §5 above and README §8.
- [ ] Smoke outputs deleted from anything you share (`outputs/evaluation/novelty*`).
