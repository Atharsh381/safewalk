# Experiments

| Folder | What it answers | Run |
| --- | --- | --- |
| `e1_error_propagation/` | **Paper experiment.** How do video-classifier errors change route decisions? | `python experiments/e1_error_propagation/run.py` then `analyze.py` |
| `model_comparison/` | Which ML model classifies UCF-Crime features best (accuracy, ROC)? Needs features | `python experiments/model_comparison/compare_models.py --help` |
| `novelty/` | C1–C6 novelty experiments and the uncertainty suite (smoke mode without real data) | `python experiments/novelty/run_novelty_experiments.py --smoke --quick` |
| `baseline/` | End-to-end demo and the original detection/risk/routing evaluation | `python experiments/baseline/demo_end_to_end.py` |

Run everything from the repository root.
