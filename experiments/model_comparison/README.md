# Model comparison

`compare_models.py` trains nine classifiers on the same UCF-Crime features and
the same split-by-video train/val/test split as R3D-18 and the Random Forest
baseline. It reports accuracy, ROC curves and the rest side by side.

**This folder contains no real results yet.** Your ZIP has no UCF-Crime videos
or features, so the numbers can only come from running the script on your
data. `example_output_SYNTHETIC/` shows what the outputs look like; every number
in it comes from fabricated features and must not be reported.

## Run it

```bash
pip install scikit-learn matplotlib            # xgboost optional; added if installed

python experiments/model_comparison/compare_models.py \
    --data data/raw/UCF-Crime \
    --features data/raw/features/c3d --feature-type c3d

python experiments/model_comparison/compare_models.py --smoke   # pipeline check only
```

Run once per feature set (`c3d`, `inception`, `i3d`, …) to compare features too.

## Models compared

Logistic regression · Linear SVM (calibrated) · RBF SVM · k-NN · Gaussian naive
Bayes · Random forest · Extra trees · Histogram gradient boosting · MLP ·
XGBoost (only if installed). Each uses class weighting where sklearn supports
it, because UCF-Crime is imbalanced.

## How "best" is decided

The best model is **selected on the validation split** (default: macro-F1,
change with `--rank-by accuracy|balanced_accuracy|roc_auc_ovr|crime_auc`) and
then **reported on the test split**. Choosing on test would leak it into the
decision. So the selected model need not top the test table — the synthetic
example shows exactly that.

Accuracy is reported, but it is not the default ranking metric: a model that
predicts Normal more often can score well on accuracy while missing crimes.

## Outputs (`experiments/model_comparison/results_<feature-type>/`)

| File | What it shows |
| --- | --- |
| `report.md` | Ranked table with 95% bootstrap intervals and the selected model |
| `results.csv`, `results.json` | Every metric, validation and test, plus training time |
| `roc_crime_vs_normal.png` | Crime-vs-Normal ROC for all models, AUC in the legend |
| `pr_crime_vs_normal.png` | Precision-recall for the same task |
| `roc_per_class_best.png` | One-vs-rest ROC per crime class for the selected model |
| `confusion_matrices.png` | Row-normalised confusion matrix per model |
| `metrics_comparison.png` | Accuracy, balanced accuracy, macro-F1, AUC with intervals |

## Adding R3D-18 or a 2026 model (DeSC)

Export per-video test probabilities to a CSV and pass `--extra-scores file.csv
--extra-name "R3D-18"`. Columns: `video_id`, then one column per class name; or
`video_id,crime_score` for an anomaly detector such as DeSC (binary metrics
only). External models appear in the tables and ROC plots but are never
"selected", because they have no validation scores here.

## Caveats to state in a report

- Features pooled per video (mean by default): these are video-level results.
- The test split is small (~120 videos in the 8-class run), so intervals are wide.
- The 8 Normal test videos in the earlier run make the false-alarm rate fragile.
