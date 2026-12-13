#!/usr/bin/env python3
"""
Compare machine-learning models for PedSafe's crime classifier.

Every model is trained on the SAME pre-extracted UCF-Crime features (Inception,
C3D or I3D -- whatever your Kaggle mirror ships) with the SAME split-by-video
train/val/test split that R3D-18 and the Random Forest baseline use, so the
numbers are directly comparable.

    python experiments/model_comparison/compare_models.py \
        --data data/raw/UCF-Crime \
        --features data/raw/features/c3d --feature-type c3d \
        --out experiments/model_comparison/results_c3d

    # pipeline check on fabricated features -- NOT results:
    python experiments/model_comparison/compare_models.py --smoke

Outputs (in --out): results.csv, results.json, report.md and five figures:
roc_crime_vs_normal.png, pr_crime_vs_normal.png, roc_per_class_best.png,
confusion_matrices.png, metrics_comparison.png.

HOW "BEST" IS CHOSEN. The best model is picked on the VALIDATION split by
--rank-by (default macro-F1), then reported on the TEST split. Picking it on
test would leak the test set into the choice and inflate the headline number.
Accuracy is reported but is not the default ranking metric: with UCF-Crime's
class imbalance a model can score well on accuracy and still miss crimes.

OPTIONAL: --extra-scores adds another model's per-video test probabilities
(e.g. R3D-18, or a 2026 anomaly detector such as DeSC) to the same tables and
ROC/PR plots. CSV columns: video_id, then either one probability column per
class name, or a single `crime_score` column (binary metrics only).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SMOKE_BANNER = "SYNTHETIC FEATURES: pipeline check, not a result"
RANK_METRICS = ("macro_f1", "accuracy", "balanced_accuracy", "roc_auc_ovr", "crime_auc")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_models(seed: int, n_train: int) -> Dict[str, object]:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, LinearSVC

    k = max(3, min(15, int(round(np.sqrt(n_train) / 2))))
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, class_weight="balanced", C=0.5)),
        "Linear SVM (calibrated)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", C=0.05, max_iter=5000), cv=3)),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=3.0, probability=True, class_weight="balanced", random_state=seed)),
        f"k-NN (k={k})": make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=k, weights="distance")),
        "Gaussian naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
        "Random forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            n_jobs=-1, random_state=seed),
        "Extra trees": ExtraTreesClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            n_jobs=-1, random_state=seed),
        "Gradient boosting (HGB)": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=seed),
        "MLP (1 hidden layer)": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True,
            max_iter=500, random_state=seed)),
    }
    try:  # optional, only if installed
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.5, random_state=seed, n_jobs=-1)
    except ImportError:
        pass
    return models


def proba_full(clf, X: np.ndarray, n_classes: int) -> np.ndarray:
    """predict_proba aligned to 0..n_classes-1 even if training missed a class."""
    p = clf.predict_proba(X)
    out = np.zeros((X.shape[0], n_classes))
    out[:, np.asarray(clf.classes_, dtype=int)] = p
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _metrics(y: np.ndarray, P: np.ndarray, normal_idx: Optional[int], binary_only=False) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                 balanced_accuracy_score, f1_score, roc_auc_score)

    m: dict = {}
    if not binary_only:
        pred = P.argmax(1)
        m["accuracy"] = accuracy_score(y, pred)
        m["balanced_accuracy"] = balanced_accuracy_score(y, pred)
        m["macro_f1"] = f1_score(y, pred, average="macro", zero_division=0)
        m["weighted_f1"] = f1_score(y, pred, average="weighted", zero_division=0)
        aucs = [roc_auc_score(y == k, P[:, k]) for k in range(P.shape[1])
                if 0 < (y == k).sum() < len(y)]
        m["roc_auc_ovr"] = float(np.mean(aucs)) if aucs else None
    if normal_idx is not None:
        crime = y != normal_idx
        score = 1.0 - P[:, normal_idx]
        if 0 < crime.sum() < len(y):
            m["crime_auc"] = roc_auc_score(crime, score)
            m["crime_ap"] = average_precision_score(crime, score)
        if not binary_only:
            alarm = P.argmax(1) != normal_idx
            m["crime_recall"] = float(alarm[crime].mean()) if crime.any() else None
            m["false_alarm_rate"] = float(alarm[~crime].mean()) if (~crime).any() else None
    return m


def bootstrap_ci(y, P, normal_idx, keys, n_boot=1000, seed=0, binary_only=False) -> dict:
    """95% percentile intervals: the test set is small, so state the spread."""
    import warnings

    rng = np.random.default_rng(seed)
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a resample may lack a class
            mm = _metrics(y[idx], P[idx], normal_idx, binary_only)
        for k in keys:
            if mm.get(k) is not None:
                draws[k].append(mm[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in draws.items() if len(v) > 20}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_real(args):
    from pedsafe.config import load_config
    from pedsafe.detection.dataset import scan_dataset, split_by_video
    from pedsafe.detection.feature_loader import (_normalise_video_id, build_feature_matrix,
                                                  match_features_to_videos, scan_feature_root)

    cfg = load_config(args.config).detection
    data_root = args.data or cfg.dataset_root
    if not data_root or not args.features:
        sys.exit("Give --data (UCF-Crime video root, for the split) and --features, or use --smoke.")
    videos = scan_dataset(data_root, class_subset=args.classes, min_frames=16)
    train, val, test = split_by_video(videos, val_fraction=cfg.val_fraction,
                                      test_fraction=cfg.test_fraction, seed=cfg.seed)
    feats = scan_feature_root(args.features, args.feature_type, class_subset=args.classes)
    matched, report = match_features_to_videos(videos, feats, frame_pooling=args.pooling)
    report.print_report()

    def subset(recs):
        keep = {}
        for vr in recs:
            vid = _normalise_video_id(Path(vr.path).stem)
            if vid in matched:
                keep[vid] = matched[vid]
        return keep

    out = {}
    for name, recs in (("train", train), ("val", val), ("test", test)):
        X, cls, ids = build_feature_matrix(subset(recs), args.pooling)
        out[name] = (X, cls, ids)
    note = (f"{report.n_matched}/{report.n_videos} videos matched to {args.feature_type} "
            f"features; split by video (seed {cfg.seed}).")
    return out, note


def load_smoke(seed: int = 0):
    """Fabricated, class-structured features. Exists only to exercise the code."""
    rng = np.random.default_rng(seed)
    classes = ["Abuse", "Arrest", "Fighting", "RoadAccidents", "Robbery",
               "Shoplifting", "Stealing", "Normal"]
    counts = [50, 50, 50, 150, 150, 50, 100, 150]
    dim = 96
    means = rng.normal(0, 1.0, (len(classes), dim))
    means[-1] *= 0.4  # Normal sits near the middle, as it overlaps everything
    rows = []
    for ci, (c, n) in enumerate(zip(classes, counts)):
        X = means[ci] + rng.normal(0, 3.2, (n, dim))
        for j, x in enumerate(X):
            rows.append((x, c, f"{c}{j:03d}_x264"))
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    out = {"train": [], "val": [], "test": []}
    for x, c, vid in rows:
        u = rng.random()
        out["train" if u < 0.7 else "val" if u < 0.85 else "test"].append((x, c, vid))
    data = {k: (np.vstack([r[0] for r in v]), [r[1] for r in v], [r[2] for r in v])
            for k, v in out.items()}
    return data, f"{SMOKE_BANNER}. {len(rows)} fake videos, {dim}-dim Gaussian features."


def load_extra(path: str, test_ids: List[str], classes: List[str]):
    """External per-video scores, aligned to the test videos."""
    from pedsafe.detection.feature_loader import _normalise_video_id

    with open(path, newline="") as fh:
        rows = {_normalise_video_id(r["video_id"]): r for r in csv.DictReader(fh)}
    keep = [i for i, v in enumerate(test_ids) if _normalise_video_id(v) in rows]
    if not keep:
        raise SystemExit(f"--extra-scores: no video_id in {path} matches a test video")
    first = next(iter(rows.values()))
    if all(c in first for c in classes):
        P = np.array([[float(rows[_normalise_video_id(test_ids[i])][c]) for c in classes] for i in keep])
        return keep, P, False
    if "crime_score" not in first:
        raise SystemExit("--extra-scores needs one column per class or a crime_score column")
    s = np.array([float(rows[_normalise_video_id(test_ids[i])]["crime_score"]) for i in keep])
    P = np.zeros((len(keep), len(classes)))
    if "Normal" in classes:
        P[:, classes.index("Normal")] = 1.0 - s
    return keep, P, True


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_figures(out: Path, results: list, curves: dict, best: str, classes: List[str],
                 normal_idx: Optional[int], y_test, banner: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

    grey, accent = "#9aa3ad", "#1f6feb"

    def finish(fig, name):
        if banner:
            fig.text(0.5, 0.995, banner, ha="center", va="top", color="#c0392b",
                     fontsize=10, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97 if banner else 1))
        fig.savefig(out / name, dpi=150)
        plt.close(fig)

    ranked = [r["model"] for r in results]
    if normal_idx is not None:
        crime = y_test != normal_idx
        for kind in ("roc", "pr"):
            fig, ax = plt.subplots(figsize=(7, 5.5))
            for name in ranked:  # legend in ranked order; zorder lifts the selected one
                yy, P = curves[name]
                c = yy != normal_idx
                if not (0 < c.sum() < len(c)):
                    continue
                s = 1 - P[:, normal_idx]
                r = next(x for x in results if x["model"] == name)
                is_best = name == best
                if kind == "roc":
                    fx, fy, _ = roc_curve(c, s)
                    lab = f"{name}  AUC {r['test'].get('crime_auc', float('nan')):.3f}"
                else:
                    fy, fx, _ = precision_recall_curve(c, s)
                    lab = f"{name}  AP {r['test'].get('crime_ap', float('nan')):.3f}"
                ax.plot(fx, fy, color=accent if is_best else grey,
                        lw=2.6 if is_best else 1.0, alpha=1 if is_best else 0.8,
                        label=lab + ("  (selected)" if is_best else ""), zorder=3 if is_best else 2)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], ls="--", color="#555", lw=0.8, label="chance")
                _style(ax, "Crime vs Normal ROC, test videos", "False alarm rate (Normal flagged as crime)",
                       "Crime recall")
            else:
                base = crime.mean()
                ax.axhline(base, ls="--", color="#555", lw=0.8, label=f"chance = {base:.2f}")
                _style(ax, "Crime vs Normal precision-recall, test videos", "Recall", "Precision")
            ax.legend(fontsize=7.5, loc="lower right" if kind == "roc" else "lower left", frameon=False)
            finish(fig, f"{kind}_crime_vs_normal.png")

    # Per-class one-vs-rest ROC for the selected model.
    yy, P = curves[best]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cmap = plt.get_cmap("tab10")
    for k, cname in enumerate(classes):
        pos = yy == k
        if not (0 < pos.sum() < len(pos)):
            continue
        fx, fy, _ = roc_curve(pos, P[:, k])
        from sklearn.metrics import auc
        ax.plot(fx, fy, color=cmap(k % 10), lw=1.4, label=f"{cname}  AUC {auc(fx, fy):.3f}  (n={pos.sum()})")
    ax.plot([0, 1], [0, 1], ls="--", color="#555", lw=0.8)
    _style(ax, f"Per-class ROC (one-vs-rest), {best}", "False positive rate", "True positive rate")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    finish(fig, "roc_per_class_best.png")

    # Confusion matrices, row-normalised.
    multi = [n for n in ranked if not next(r for r in results if r["model"] == n)["binary_only"]]
    cols = 3
    rows_ = int(np.ceil(len(multi) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(cols * 4.2, rows_ * 3.9))
    axes = np.atleast_1d(axes).ravel()
    short = [c[:5] for c in classes]
    for ax, name in zip(axes, multi):
        yy, P = curves[name]
        cm = confusion_matrix(yy, P.argmax(1), labels=list(range(len(classes)))).astype(float)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), short, fontsize=7)
        ax.set_title(name + ("  (selected)" if name == best else ""), fontsize=9,
                     color=accent if name == best else "black")
        for i in range(len(classes)):
            ax.text(i, i, f"{cm[i, i]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if cm[i, i] > 0.5 else "black")
    for ax in axes[len(multi):]:
        ax.axis("off")
    fig.supxlabel("Predicted class"); fig.supylabel("True class (rows sum to 1)")
    finish(fig, "confusion_matrices.png")

    # Headline metrics with 95% bootstrap intervals.
    keys = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"),
            ("macro_f1", "Macro-F1"), ("crime_auc", "Crime-vs-Normal AUC")]
    fig, axes = plt.subplots(1, len(keys), figsize=(15, 0.42 * len(results) + 1.8), sharey=True)
    names = [r["model"] for r in results]
    for ax, (k, lab) in zip(axes, keys):
        for i, r in enumerate(results):
            v = r["test"].get(k)
            if v is None:
                continue
            lo, hi = r["test_ci"].get(k, [v, v])
            col = accent if r["model"] == best else grey
            ax.barh(i, v, color=col, height=0.62)
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="#333", lw=0.9, capsize=2)
            inside = v >= 0.2
            ax.text(0.015 if inside else hi + 0.02, i, f"{v:.3f}", va="center",
                    ha="left", fontsize=7.5,
                    color="white" if inside else "black")
        ax.set_xlim(0, 1.08); ax.set_title(lab, fontsize=10, loc="left")
        ax.grid(axis="x", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(names)), names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Test-set metrics, 95% bootstrap intervals (blue = model selected on validation)",
                 x=0.01, ha="left", y=0.94 if banner else 0.99, fontsize=10)
    finish(fig, "metrics_comparison.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="UCF-Crime video root (used only for the split)")
    ap.add_argument("--features", help="root of pre-extracted feature files")
    ap.add_argument("--feature-type", default="c3d", help="label for the feature set, e.g. c3d, inception, i3d")
    ap.add_argument("--pooling", default="mean", choices=("mean", "max"))
    ap.add_argument("--classes", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rank-by", default="macro_f1", choices=RANK_METRICS)
    ap.add_argument("--models", nargs="*", default=None, help="subset of model names to run")
    ap.add_argument("--extra-scores", default=None, help="CSV of another model's test probabilities")
    ap.add_argument("--extra-name", default="External model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="fabricated features, pipeline check only")
    args = ap.parse_args(argv)

    if args.smoke:
        data, note = load_smoke(args.seed)
        out = Path(args.out or ROOT / "model_comparison" / "example_output_SYNTHETIC")
        banner = SMOKE_BANNER
    else:
        data, note = load_real(args)
        out = Path(args.out or ROOT / "model_comparison" / f"results_{args.feature_type}")
        banner = ""
    out.mkdir(parents=True, exist_ok=True)

    Xtr, ctr, _ = data["train"]
    Xva, cva, _ = data["val"]
    Xte, cte, ids_te = data["test"]
    classes = sorted(set(ctr) | set(cva) | set(cte), key=lambda c: (c == "Normal", c))
    idx = {c: i for i, c in enumerate(classes)}
    ytr, yva, yte = (np.array([idx[c] for c in cs]) for cs in (ctr, cva, cte))
    normal_idx = idx.get("Normal")
    if len(yva) == 0:
        sys.exit("Validation split is empty: the best model cannot be chosen without leaking the test set.")
    print(note)
    print(f"train {len(ytr)}  val {len(yva)}  test {len(yte)}  classes {classes}")

    models = build_models(args.seed, len(ytr))
    if args.models:
        models = {k: v for k, v in models.items() if k in set(args.models)}
    results, curves = [], {}
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc_ovr", "crime_auc"]
    for name, clf in models.items():
        t0 = time.time()
        try:
            clf.fit(Xtr, ytr)
        except Exception as exc:  # report and continue: one model must not sink the run
            print(f"  {name}: FAILED to train ({exc})")
            continue
        fit_s = time.time() - t0
        t1 = time.time()
        Pva, Pte = proba_full(clf, Xva, len(classes)), proba_full(clf, Xte, len(classes))
        pred_ms = (time.time() - t1) * 1000 / max(1, len(Xva) + len(Xte))
        res = {"model": name, "binary_only": False, "fit_seconds": round(fit_s, 2),
               "predict_ms_per_video": round(pred_ms, 3),
               "val": _metrics(yva, Pva, normal_idx), "test": _metrics(yte, Pte, normal_idx)}
        res["test_ci"] = bootstrap_ci(yte, Pte, normal_idx, keys, seed=args.seed)
        results.append(res)
        curves[name] = (yte, Pte)
        print(f"  {name:<26} val {args.rank_by} {res['val'].get(args.rank_by, float('nan')):.3f}"
              f"   test acc {res['test']['accuracy']:.3f}  macro-F1 {res['test']['macro_f1']:.3f}"
              f"  ({fit_s:.1f}s)")

    if args.extra_scores:
        keep, P, binary_only = load_extra(args.extra_scores, ids_te, classes)
        yk = yte[keep]
        res = {"model": args.extra_name, "binary_only": binary_only, "fit_seconds": None,
               "predict_ms_per_video": None, "val": {},
               "test": _metrics(yk, P, normal_idx, binary_only),
               "test_ci": bootstrap_ci(yk, P, normal_idx, keys, seed=args.seed, binary_only=binary_only),
               "note": f"external scores for {len(keep)}/{len(yte)} test videos; not selectable"}
        results.append(res)
        curves[args.extra_name] = (yk, P)

    selectable = [r for r in results if r["val"].get(args.rank_by) is not None]
    if not selectable:
        sys.exit("No model produced a validation score; nothing to compare.")
    best = max(selectable, key=lambda r: r["val"][args.rank_by])["model"]
    results.sort(key=lambda r: -(r["test"].get(args.rank_by) or r["test"].get("crime_auc") or 0))

    make_figures(out, results, curves, best, classes, normal_idx, yte, banner)

    # Tables
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr",
            "crime_auc", "crime_ap", "crime_recall", "false_alarm_rate"]
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "selected", f"val_{args.rank_by}"] + [f"test_{c}" for c in cols]
                   + ["test_accuracy_ci95", "test_macro_f1_ci95", "fit_seconds", "predict_ms_per_video"])
        for r in results:
            w.writerow([r["model"], r["model"] == best, r["val"].get(args.rank_by)]
                       + [r["test"].get(c) for c in cols]
                       + [r["test_ci"].get("accuracy"), r["test_ci"].get("macro_f1"),
                          r["fit_seconds"], r["predict_ms_per_video"]])
    meta = {"banner": banner or None, "data": note, "classes": classes, "rank_by": args.rank_by,
            "selected_on_validation": best, "n": {"train": len(ytr), "val": len(yva), "test": len(yte)},
            "results": results}
    (out / "results.json").write_text(json.dumps(meta, indent=1, default=float))

    def f(v):
        return "–" if v is None else f"{v:.3f}"

    lines = []
    if banner:
        lines += [f"> **{banner}.** These numbers come from fabricated features and say nothing "
                  "about any model's real accuracy. Do not report them.", ""]
    best_r = next(r for r in results if r["model"] == best)
    lines += [
        f"# Model comparison ({'smoke' if banner else args.feature_type} features)", "",
        f"Selected on validation by {args.rank_by}: **{best}** "
        f"(test macro-F1 {f(best_r['test']['macro_f1'])}, accuracy {f(best_r['test']['accuracy'])}, "
        f"crime-vs-Normal AUC {f(best_r['test'].get('crime_auc'))}).", "",
        f"Data: {note} Train {len(ytr)}, validation {len(yva)}, test {len(yte)} videos.", "",
        "| Model | Accuracy | Balanced acc. | Macro-F1 | OvR AUC | Crime AUC | Crime recall | False alarms | Accuracy 95% CI |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        t, ci = r["test"], r["test_ci"].get("accuracy")
        name = r["model"] + (" (selected)" if r["model"] == best else "")
        lines.append(f"| {name} | {f(t.get('accuracy'))} | {f(t.get('balanced_accuracy'))} | "
                     f"{f(t.get('macro_f1'))} | {f(t.get('roc_auc_ovr'))} | {f(t.get('crime_auc'))} | "
                     f"{f(t.get('crime_recall'))} | {f(t.get('false_alarm_rate'))} | "
                     f"{'–' if not ci else f'{ci[0]:.3f}–{ci[1]:.3f}'} |")
    lines += ["", "Rows are sorted by test " + args.rank_by + "; the selected model was chosen on "
              "validation, so it need not top this table. Overlapping intervals mean the test set "
              "cannot separate those models.", "",
              "Figures: `roc_crime_vs_normal.png`, `pr_crime_vs_normal.png`, `roc_per_class_best.png`, "
              "`confusion_matrices.png`, `metrics_comparison.png`."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"\nSelected on validation: {best}\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
