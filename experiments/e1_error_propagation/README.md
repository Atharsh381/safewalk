# E1 — Detector error propagation into route decisions

Measures how the R3D-18 detector's mistakes change the routes PedSafe recommends, against video-level ground truth, on the real Bengaluru network. Design, research questions and findings: `docs/research/RESEARCH_GAP.md`.

```bash
python experiments/e1_error_propagation/run.py --layouts 9 --near 80 --random 30   # about 9 minutes
python experiments/e1_error_propagation/analyze.py
```

`run.py` writes `results/per_pair.csv`, `per_camera.csv`, `video_audit.json` and `run_meta.json`. `analyze.py` writes `results/summary.json` and `summary.md`, the figures in `paper/figures/`, and the tables and number macros in `paper/tables/`. The paper reads its numbers from `paper/tables/e1_macros.tex`, so re-running both scripts updates the paper.

The shipped results come from seed 2026, 10 layouts, 800 near-camera and 300 random trips. They took 528 s on a 1-core sandbox.
