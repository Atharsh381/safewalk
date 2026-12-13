# Which 2026 algorithm fits PedSafe — and how it plugs in

**Recommendation: DeSC**, a weakly supervised video anomaly detector, used as a
gate in front of R3D-18. DeSC decides *whether* a clip contains a crime; R3D-18
keeps deciding *which* crime. Searched and written October 2026.

- Paper: *Decoupled Sensitivity-Consistency Learning for Weakly Supervised Video
  Anomaly Detection*, Zheng et al., accepted at ICME 2026 —
  <https://arxiv.org/abs/2603.19780>
- Code (public, per the paper): <https://github.com/imzht/DeSC>
- Reported by the authors: 89.37% frame-level AUC on UCF-Crime. **I have not
  reproduced this.** It is also not comparable to PedSafe's 8-class video-level
  macro-F1: it measures a different task (anomalous vs normal, per frame).

## Why this, and not a new routing or risk algorithm

PedSafe's weakest link is the crime-vs-Normal decision, not route search. The
Dijkstra router with the length-additive cost is already exact. In the shipped
Bengaluru bundle, detector errors decide where hotspots appear:

| Camera | Video it holds | What R3D-18 said | Resulting risk |
| --- | --- | --- | --- |
| bcam_0044 | Normal | 31 of 39 clips RoadAccidents | 0.84 (4th highest in the city) |
| bcam_0063 | Robbery | 0 of 19 clips crime | 0.00 (no hotspot) |

A weakly supervised anomaly detector is trained for exactly this decision,
using only video-level labels (which is all UCF-Crime has), and it localises
the anomaly in time. That also addresses README §6.2: most clips of an
untrimmed "Robbery" video show no robbery.

DeSC is the best fit among the 2026 options I found because it has public
code, so you can run it instead of re-implementing it from a paper.

## Other 2026 work considered

| Paper | What it does | Why not chosen |
| --- | --- | --- |
| SESAD, arXiv [2607.10298](https://arxiv.org/abs/2607.10298) (Jul 2026) | Structured evidence selection for WS-VAD; authors report 88.46 AUC on UCF-Crime | Lower reported AUC than DeSC; I did not find a code link |
| LAS-VAD, arXiv [2603.00550](https://arxiv.org/abs/2603.00550) (CVPR 2026) | Anomaly-connected components and intention reasoning for WS-VAD | Good candidate; I did not check for public code |
| Caption-Mediated Perceived-Safety Estimation for Pedestrian Routing, arXiv [2609.38479](https://arxiv.org/abs/2609.38479) (Sep 2026) | Scores perceived street safety from street-level images via VLM captions, then routes | Needs street imagery PedSafe lacks, and scores perceived safety, not crime. Its finding that routes barely change below 1 km matches what we saw on Cubbon Park → Vidhana Soudha |

## What changed in the code (small, backwards compatible)

- `pedsafe/detection/infer.py` — `detection_from_probs` takes an optional
  `anomaly_score`. Without it, behaviour is byte-for-byte the old rule. With it:
  crime iff `anomaly_score ≥ anomaly_threshold`; class = top non-Normal class;
  confidence = `anomaly_score × P(class | not Normal)`. Treating the two models
  as answering separate questions is a modelling assumption — state it.
- `pedsafe/detection/anomaly_gate.py` (new) — re-gates an existing detections
  file using a CSV of per-snippet anomaly scores.
- `tests/test_safety_features.py` — gate tests (a false alarm is suppressed, a
  missed crime is recovered, default unchanged).

## How to use it

1. Re-run PedSafe inference so every detection keeps its probability vector
   (the shipped bundle has none — see `tools/audit_research_readiness.py`).
2. Run DeSC with its own repository on the same videos. Follow its README for
   feature extraction and checkpoints; I have not verified its output format.
3. Convert DeSC's per-snippet scores to PedSafe's CSV:
   `video,start_frame,end_frame,score` (score in 0–1, `video` = file stem).
4. Gate the detections and rebuild the city:

   ```bash
   python -m pedsafe.detection.anomaly_gate --detections outputs/detections.json \
       --scores outputs/desc_scores.csv --out outputs/detections_gated.json \
       --clip-frames <frames per inference window> --threshold 0.5
   ```

5. Tune `--threshold` on the **validation** split, never on test.
6. Compare honestly: add DeSC's per-video crime score to the model comparison
   with `--extra-scores` (a `crime_score` column) — see `experiments/model_comparison/README.md`.

Nothing in this file is a result. No 2026 model was trained or run here.
