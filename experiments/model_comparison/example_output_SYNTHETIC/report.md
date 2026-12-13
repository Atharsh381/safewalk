> **SYNTHETIC FEATURES: pipeline check, not a result.** These numbers come from fabricated features and say nothing about any model's real accuracy. Do not report them.

# Model comparison (smoke features)

Selected on validation by macro_f1: **MLP (1 hidden layer)** (test macro-F1 0.723, accuracy 0.754, crime-vs-Normal AUC 0.923).

Data: SYNTHETIC FEATURES: pipeline check, not a result. 750 fake videos, 96-dim Gaussian features. Train 532, validation 96, test 122 videos.

| Model | Accuracy | Balanced acc. | Macro-F1 | OvR AUC | Crime AUC | Crime recall | False alarms | Accuracy 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RBF SVM | 0.787 | 0.784 | 0.767 | 0.979 | 0.934 | 0.926 | 0.357 | 0.713–0.861 |
| Logistic regression | 0.762 | 0.747 | 0.733 | 0.969 | 0.918 | 0.915 | 0.357 | 0.689–0.836 |
| MLP (1 hidden layer) (selected) | 0.754 | 0.710 | 0.723 | 0.965 | 0.923 | 0.883 | 0.286 | 0.680–0.828 |
| Gaussian naive Bayes | 0.754 | 0.689 | 0.694 | 0.970 | 0.915 | 0.883 | 0.250 | 0.688–0.836 |
| Linear SVM (calibrated) | 0.721 | 0.683 | 0.675 | 0.959 | 0.898 | 0.894 | 0.464 | 0.647–0.795 |
| k-NN (k=12) | 0.656 | 0.562 | 0.585 | 0.903 | 0.783 | 0.904 | 0.536 | 0.574–0.738 |
| Extra trees | 0.656 | 0.500 | 0.481 | 0.956 | 0.865 | 0.851 | 0.429 | 0.574–0.746 |
| Gradient boosting (HGB) | 0.566 | 0.482 | 0.469 | 0.913 | 0.815 | 0.872 | 0.607 | 0.475–0.648 |
| Random forest | 0.590 | 0.468 | 0.454 | 0.927 | 0.808 | 0.830 | 0.571 | 0.508–0.672 |

Rows are sorted by test macro_f1; the selected model was chosen on validation, so it need not top this table. Overlapping intervals mean the test set cannot separate those models.

Figures: `roc_crime_vs_normal.png`, `pr_crime_vs_normal.png`, `roc_per_class_best.png`, `confusion_matrices.png`, `metrics_comparison.png`.
