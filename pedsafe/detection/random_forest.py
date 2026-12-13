"""
Random Forest baseline(s) on PRE-EXTRACTED features -- Inception and C3D.

--------------------------------------------------------------------------
WHY THIS EXISTS, AND WHY IT IS A BASELINE, NOT A REPLACEMENT FOR R3D-18
--------------------------------------------------------------------------
The README already applies this discipline to the risk model: "if the full
model cannot beat [a much simpler baseline], its complexity is not earning
its keep." The same applies to detection. R3D-18 is expensive to train
(hours of GPU time, motion-aware). A Random Forest on pre-extracted
per-video feature vectors is cheap (minutes, CPU-only) and answers a
concrete question worth reporting: does R3D-18's motion modelling actually
buy anything over a much simpler frame-feature classifier on this dataset?

Two SEPARATE Random Forests are trained here, one per feature type, and
their results are NEVER averaged or combined:

    Inception features (2D, appearance only)  -> one Random Forest
    C3D features       (3D, includes motion)  -> a second Random Forest

Keeping them separate is what makes the comparison meaningful. If the
Inception-based Random Forest performs nearly as well as the C3D one, that
is evidence the videos are being told apart mostly by *scene appearance*
(e.g. specific camera locations correlating with specific crime types)
rather than motion -- worth stating plainly in a report, not hidden by
blending the two feature types into one model.

--------------------------------------------------------------------------
SAME SPLIT DISCIPLINE AS R3D-18
--------------------------------------------------------------------------
This module does NOT invent its own train/val/test split. It calls the
exact same `split_by_video` used by detection/train.py, over the same video
root, with the same seed -- so Random Forest and R3D-18 are evaluated on
IDENTICAL held-out test videos and their metrics are directly comparable.
See detection/dataset.py's module docstring for why splitting must be done
by video, never by clip.

Run `python -m pedsafe.detection.feature_loader --verify` BEFORE this, to
confirm feature files actually match your videos on your particular mirror
of the dataset.

Usage:

    python -m pedsafe.detection.random_forest \\
        --data data/raw/UCF-Crime \\
        --inception-root data/raw/features/inception \\
        --c3d-root data/raw/features/c3d \\
        --out outputs/models/random_forest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import Config, RandomForestConfig, load_config
from ..taxonomy import CLASS_TO_INDEX, NORMAL_CLASS, UCF_CRIME_CLASSES
from .dataset import VideoRecord, scan_dataset, split_by_video
from .evaluate import (
    binary_crime_metrics,
    confusion_matrix,
    format_confusion,
    format_report,
    per_class_metrics,
    summarise,
)
from .feature_loader import (
    build_feature_matrix,
    match_features_to_videos,
    scan_feature_root,
)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray, cfg: RandomForestConfig,
):
    """Fit one sklearn RandomForestClassifier. Requires scikit-learn."""
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Random Forest baselines require scikit-learn: "
            "pip install scikit-learn"
        ) from exc

    clf = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        class_weight=cfg.class_weight,
        n_jobs=cfg.n_jobs,
        random_state=cfg.seed,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_random_forest(
    clf, X: np.ndarray, y: np.ndarray, class_names: Sequence[str], title: str,
) -> Tuple[Dict, np.ndarray]:
    """Same metric family as detection/evaluate.py, so results compare directly."""
    y_pred = clf.predict(X)
    cm = confusion_matrix(y, y_pred, len(class_names))
    rows = per_class_metrics(cm, class_names)
    summary = summarise(rows, cm)
    binary = binary_crime_metrics(y, y_pred, list(class_names))
    print(format_report(rows, summary, binary, title))
    print()
    print(format_confusion(cm, class_names))
    return {"per_class": rows, "summary": summary, "binary": binary}, cm


# ---------------------------------------------------------------------------
# End-to-end: video root + feature root -> trained + evaluated model
# ---------------------------------------------------------------------------


def run_one_feature_type(
    feature_type: str,
    feature_root: str,
    video_records: List[VideoRecord],
    train: List[VideoRecord],
    val: List[VideoRecord],
    test: List[VideoRecord],
    cfg: RandomForestConfig,
    out_dir: Path,
    class_subset: Optional[Sequence[str]] = None,
) -> Dict:
    print(f"\n{'=' * 74}\nRANDOM FOREST -- {feature_type.upper()} FEATURES\n{'=' * 74}")

    feats = scan_feature_root(feature_root, feature_type, class_subset=class_subset)
    matched, match_report = match_features_to_videos(
        video_records, feats, frame_pooling=cfg.frame_pooling
    )
    match_report.print_report()
    if match_report.n_matched == 0:
        raise RuntimeError(
            f"No {feature_type} feature files matched any video. "
            "Run `python -m pedsafe.detection.feature_loader --verify` first."
        )
    if match_report.n_matched / max(match_report.n_videos, 1) < 0.5:
        print(
            f"  !! Proceeding with only {match_report.n_matched}/{match_report.n_videos} "
            "videos matched. Results below describe THIS reduced subset, "
            "not the full dataset -- state that explicitly if you report these numbers."
        )

    def subset_matched(records: List[VideoRecord]):
        from .dataset import _normalise_class_name  # noqa: F401
        from .feature_loader import _normalise_video_id
        keep = {}
        for vr in records:
            vid = _normalise_video_id(Path(vr.path).stem)
            if vid in matched:
                keep[vid] = matched[vid]
        return keep

    train_matched = subset_matched(train)
    val_matched = subset_matched(val)
    test_matched = subset_matched(test)

    if not train_matched or not test_matched:
        raise RuntimeError(
            f"After matching, train ({len(train_matched)}) or test "
            f"({len(test_matched)}) is empty for {feature_type}. Cannot train."
        )

    X_train, cls_train, _ = build_feature_matrix(train_matched, cfg.frame_pooling)
    X_val, cls_val, _ = build_feature_matrix(val_matched, cfg.frame_pooling)
    X_test, cls_test, _ = build_feature_matrix(test_matched, cfg.frame_pooling)

    class_names = UCF_CRIME_CLASSES
    y_train = np.array([CLASS_TO_INDEX[c] for c in cls_train])
    y_val = np.array([CLASS_TO_INDEX[c] for c in cls_val]) if cls_val else None
    y_test = np.array([CLASS_TO_INDEX[c] for c in cls_test])

    print(f"\nTraining Random Forest on {X_train.shape[0]} videos, "
          f"{X_train.shape[1]}-dim {feature_type} features "
          f"({cfg.n_estimators} trees)...")
    clf = train_random_forest(X_train, y_train, cfg)

    if y_val is not None and len(y_val) > 0:
        evaluate_random_forest(clf, X_val, y_val, class_names,
                                title=f"Validation -- Random Forest ({feature_type})")

    test_metrics, cm = evaluate_random_forest(
        clf, X_test, y_test, class_names,
        title=f"TEST -- Random Forest ({feature_type})",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"random_forest_{feature_type}.joblib"
    try:
        import joblib
        joblib.dump(clf, model_path)
        print(f"\nSaved model: {model_path}")
    except ImportError:  # pragma: no cover
        print("\n(joblib not installed -- skipping model save; metrics above are still valid)")

    report_path = out_dir / f"random_forest_{feature_type}_report.json"
    report_path.write_text(json.dumps({
        "feature_type": feature_type,
        "match_report": match_report.to_dict(),
        "n_train": len(y_train), "n_val": int(len(y_val) if y_val is not None else 0),
        "n_test": len(y_test),
        "test_metrics": test_metrics,
        "config": cfg.__dict__,
    }, indent=2, default=str))
    print(f"Saved report: {report_path}")

    return test_metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None, help="UCF-Crime video root (for the split)")
    ap.add_argument("--inception-root", default=None)
    ap.add_argument("--c3d-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/models/random_forest")
    ap.add_argument("--min-frames", type=int, default=16)
    ap.add_argument("--n-estimators", type=int, default=None)
    ap.add_argument("--classes", nargs="*", default=None)
    args = ap.parse_args()

    full: Config = load_config(args.config)
    dcfg = full.detection
    rcfg = full.random_forest

    data_root = args.data or dcfg.dataset_root
    inception_root = args.inception_root or rcfg.inception_root
    c3d_root = args.c3d_root or rcfg.c3d_root
    if not data_root:
        ap.error("no dataset root given: pass --data, or set detection.dataset_root")
    if not inception_root and not c3d_root:
        ap.error("give at least one of --inception-root / --c3d-root")
    if args.n_estimators is not None:
        rcfg.n_estimators = args.n_estimators

    video_records = scan_dataset(data_root, class_subset=args.classes,
                                  min_frames=args.min_frames)
    train, val, test = split_by_video(
        video_records, val_fraction=dcfg.val_fraction,
        test_fraction=dcfg.test_fraction, seed=dcfg.seed,
    )
    print(f"Video split: train {len(train)}  val {len(val)}  test {len(test)}  "
          f"(total {len(video_records)})")

    out_dir = Path(args.out)
    results = {}
    for feature_type, root in (("inception", inception_root), ("c3d", c3d_root)):
        if not root:
            continue
        results[feature_type] = run_one_feature_type(
            feature_type, root, video_records, train, val, test,
            rcfg, out_dir, class_subset=args.classes,
        )

    if len(results) == 2:
        print(f"\n{'=' * 74}\nINCEPTION vs C3D -- headline comparison\n{'=' * 74}")
        for ft, res in results.items():
            print(f"  {ft:<10} macro-F1 = {res['summary']['macro_f1']:.3f}   "
                  f"crime-recall = {res['binary']['recall']:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
