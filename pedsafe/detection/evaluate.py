"""
Detection evaluation: how good is the 3D-CNN, honestly?

Run:

    python -m pedsafe.detection.evaluate \\
        --checkpoint outputs/models/best.pt \\
        --splits outputs/models/splits.json

WHAT IS REPORTED AND WHY
------------------------
Accuracy alone is close to meaningless on UCF-Crime. With Normal videos
dominating, a model that never predicts a crime can post a high accuracy while
being completely useless for the task. So the report leads with per-class
recall and macro-F1, and treats overall accuracy as a footnote.

  per-class recall      Of the Assault clips, how many did we catch? This is
                        the number that matters for a safety system: a missed
                        assault is a pedestrian routed into danger.
  per-class precision   Of the clips we called Assault, how many were? Low
                        precision means false alarms inflate the risk field
                        and send people on pointless detours, which destroys
                        trust in the recommendation.
  macro-F1              Precision and recall averaged with EQUAL weight per
                        class, so rare classes count as much as common ones.
                        The headline number.
  confusion matrix      Which classes get mistaken for which. Far more useful
                        than any scalar: Shoplifting confused with Stealing is
                        a mild problem, while Assault confused with Normal is
                        the failure mode that gets someone hurt.
  crime-vs-normal       The binary view: collapse all 13 crime classes into
                        "crime" and measure detection of crime-in-general.
                        The system only needs the class to weight severity;
                        getting the binary decision right matters more.

EVALUATE EACH VIDEO AS A WHOLE, NOT CLIP BY CLIP
------------------------------------------------
The dataset gives labels per video, so the fair question is "did the system
identify what this video contains?" -- not "did it label every 2-second window
correctly", which is unanswerable because most windows in an anomaly video
contain no anomaly (see dataset.py). Both are computed; the video-level number
is the one to report, with the clip-level number shown as context.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

from ..config import DetectionConfig
from ..taxonomy import NORMAL_CLASS
from .dataset import UCFCrimeClipDataset, VideoRecord
from .model import load_checkpoint, resolve_device


# ---------------------------------------------------------------------------
# Metrics (implemented directly so the report can state exactly what was computed)
# ---------------------------------------------------------------------------


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> np.ndarray:
    """Rows are true classes, columns are predictions."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_metrics(cm: np.ndarray, class_names: Sequence[str]) -> List[Dict]:
    out = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            0.0 if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
        out.append(
            {
                "class": name, "support": support, "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall, "f1": f1,
            }
        )
    return out


def summarise(rows: List[Dict], cm: np.ndarray) -> Dict[str, float]:
    present = [r for r in rows if r["support"] > 0]
    total = cm.sum()
    correct = int(np.trace(cm))
    macro_f1 = float(np.mean([r["f1"] for r in present])) if present else 0.0
    weighted_f1 = (
        float(sum(r["f1"] * r["support"] for r in present) / max(total, 1))
        if present else 0.0
    )
    # Balanced accuracy = mean per-class recall. Immune to class imbalance,
    # unlike plain accuracy, and directly comparable to 1/n_classes as chance.
    balanced = float(np.mean([r["recall"] for r in present])) if present else 0.0
    return {
        "accuracy": correct / max(total, 1),
        "balanced_accuracy": balanced,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "n_samples": int(total),
        "n_classes_present": len(present),
    }


def binary_crime_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]
) -> Dict[str, float]:
    """Collapse to crime vs Normal — the decision the risk engine relies on."""
    normal_idx = (
        class_names.index(NORMAL_CLASS) if NORMAL_CLASS in class_names else -1
    )
    t = (y_true != normal_idx).astype(int)
    p = (y_pred != normal_idx).astype(int)
    tp = int(((p == 1) & (t == 1)).sum())
    fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum())
    tn = int(((p == 0) & (t == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": 0.0 if precision + recall == 0
        else 2 * precision * recall / (precision + recall),
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }


def format_report(
    rows: List[Dict], summary: Dict[str, float], binary: Dict[str, float],
    title: str,
) -> str:
    lines = [f"{title}", "=" * len(title), ""]
    lines.append(
        f"  {'class':<16}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}"
    )
    for r in sorted(rows, key=lambda r: -r["support"]):
        if r["support"] == 0:
            continue
        lines.append(
            f"  {r['class']:<16}{r['precision']:>10.3f}{r['recall']:>9.3f}"
            f"{r['f1']:>8.3f}{r['support']:>9d}"
        )
    lines += [
        "",
        f"  accuracy           {summary['accuracy']:.3f}",
        f"  balanced accuracy  {summary['balanced_accuracy']:.3f}   "
        f"(chance = {1 / max(summary['n_classes_present'], 1):.3f})",
        f"  macro F1           {summary['macro_f1']:.3f}   <- headline",
        f"  weighted F1        {summary['weighted_f1']:.3f}",
        "",
        "  crime vs Normal (binary):",
        f"    recall (crimes caught)   {binary['recall']:.3f}",
        f"    precision (of alarms)    {binary['precision']:.3f}",
        f"    false alarm rate         {binary['false_alarm_rate']:.3f}",
        f"    F1                       {binary['f1']:.3f}",
    ]
    return "\n".join(lines)


def format_confusion(cm: np.ndarray, class_names: Sequence[str]) -> str:
    keep = [i for i in range(len(class_names)) if cm[i, :].sum() > 0]
    width = max(len(class_names[i]) for i in keep) + 1 if keep else 8
    head = " " * (width + 2) + "".join(f"{class_names[j][:5]:>6}" for j in keep)
    lines = ["Confusion matrix (rows = true, columns = predicted)", head]
    for i in keep:
        row = "".join(f"{cm[i, j]:>6d}" for j in keep)
        lines.append(f"  {class_names[i]:<{width}}{row}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------


def evaluate(
    checkpoint: str | Path,
    test_records: Sequence[VideoRecord],
    cfg: Optional[DetectionConfig] = None,
    clips_per_video: int = 5,
    out_dir: str | Path = "outputs/evaluation",
    batch_size: int = 8,
) -> Dict:
    """Score the model on the held-out test videos.

    `clips_per_video` samples several evenly spaced windows from each video and
    aggregates them into one video-level prediction, which both reduces
    variance and mirrors how the deployed system watches a continuous feed.
    """
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required to evaluate")
    from torch.utils.data import DataLoader

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device("auto")
    model, class_names, saved_cfg = load_checkpoint(checkpoint, device=device, cfg=cfg)
    if cfg is None:
        valid = set(DetectionConfig().__dataclass_fields__)
        cfg = DetectionConfig(**{k: v for k, v in saved_cfg.items() if k in valid})

    ds = UCFCrimeClipDataset(
        test_records, cfg, train=False, clips_per_video=clips_per_video
    )
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    clip_true: List[int] = []
    clip_pred: List[int] = []
    clip_probs: List[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for clips, labels in loader:
            probs = torch.softmax(model(clips.to(device)), dim=1).cpu().numpy()
            clip_probs.append(probs)
            clip_pred.extend(probs.argmax(1).tolist())
            clip_true.extend(labels.numpy().tolist())

    clip_true_a = np.array(clip_true)
    clip_pred_a = np.array(clip_pred)
    probs_a = np.concatenate(clip_probs) if clip_probs else np.zeros((0, 1))
    n_classes = len(class_names)

    # -- clip level -------------------------------------------------------
    cm_clip = confusion_matrix(clip_true_a, clip_pred_a, n_classes)
    rows_clip = per_class_metrics(cm_clip, class_names)
    sum_clip = summarise(rows_clip, cm_clip)
    bin_clip = binary_crime_metrics(clip_true_a, clip_pred_a, list(class_names))

    # -- video level ------------------------------------------------------
    # Average the softmax over a video's clips, then take the argmax.
    # Averaging probabilities beats majority voting here because it keeps the
    # model's confidence: one clip that is 95% sure it saw an assault should
    # outweigh four clips that are 30% sure they saw nothing in particular.
    video_true: List[int] = []
    video_pred: List[int] = []
    per_video: Dict[int, List[int]] = defaultdict(list)
    for i, (rec_idx, _k) in enumerate(ds._index):  # noqa: SLF001
        per_video[rec_idx].append(i)
    for rec_idx, idxs in sorted(per_video.items()):
        mean_probs = probs_a[idxs].mean(axis=0)
        video_pred.append(int(mean_probs.argmax()))
        video_true.append(test_records[rec_idx].label)

    video_true_a = np.array(video_true)
    video_pred_a = np.array(video_pred)
    cm_video = confusion_matrix(video_true_a, video_pred_a, n_classes)
    rows_video = per_class_metrics(cm_video, class_names)
    sum_video = summarise(rows_video, cm_video)
    bin_video = binary_crime_metrics(video_true_a, video_pred_a, list(class_names))

    # -- output -----------------------------------------------------------
    report = "\n\n".join(
        [
            format_report(rows_video, sum_video, bin_video,
                          "VIDEO-LEVEL RESULTS (report these)"),
            format_confusion(cm_video, class_names),
            format_report(rows_clip, sum_clip, bin_clip,
                          "CLIP-LEVEL RESULTS (context only — see dataset.py "
                          "on label noise)"),
        ]
    )
    print(report)

    results = {
        "checkpoint": str(checkpoint),
        "n_test_videos": len(test_records),
        "clips_per_video": clips_per_video,
        "class_names": list(class_names),
        "video_level": {
            "summary": sum_video, "per_class": rows_video,
            "binary": bin_video, "confusion_matrix": cm_video.tolist(),
        },
        "clip_level": {
            "summary": sum_clip, "per_class": rows_clip,
            "binary": bin_clip, "confusion_matrix": cm_clip.tolist(),
        },
        # The formatted text, so callers (notebooks especially) can print the
        # same report the CLI shows without reassembling it.
        "report": report,
    }
    (out_dir / "detection_results.json").write_text(json.dumps(results, indent=2))
    (out_dir / "detection_report.txt").write_text(report)

    try:
        _plot_confusion(cm_video, class_names, out_dir / "confusion_matrix.png")
        print(f"\nConfusion matrix figure -> {out_dir / 'confusion_matrix.png'}")
    except Exception as exc:  # plotting must never fail an evaluation run
        print(f"[warn] could not render confusion matrix: {exc}")

    print(f"Results -> {out_dir / 'detection_results.json'}")
    return results


def evaluate_checkpoint(
    checkpoint: str | Path,
    test_records: Sequence[VideoRecord],
    cfg: Optional[DetectionConfig] = None,
    clips_per_video: int = 5,
    out_dir: str | Path = "outputs/evaluation",
    batch_size: int = 8,
) -> Dict:
    """`evaluate` with a name that says what it takes. Returns the same dict."""
    return evaluate(
        checkpoint=checkpoint, test_records=test_records, cfg=cfg,
        clips_per_video=clips_per_video, out_dir=out_dir, batch_size=batch_size,
    )


def sweep_threshold(
    checkpoint: str | Path,
    val_records: Sequence[VideoRecord],
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    cfg: Optional[DetectionConfig] = None,
    clips_per_video: int = 5,
    batch_size: int = 8,
) -> List[Dict[str, float]]:
    """Choose `detection_threshold` by measuring, not by guessing.

    The threshold decides what the model is confident enough to call a
    detection, and it is the single knob with the most influence on the risk
    map. Too low and every quiet street collects false alarms; too high and
    real incidents never reach the router.

    RUN THIS ON THE VALIDATION SPLIT. Tuning a threshold on test data turns
    test into a second validation set, and every number you then report from
    it is optimistic. The function does not enforce which records you pass --
    it cannot -- so this is on you.

    Returns one row per threshold with crime-vs-Normal precision, recall, F1
    and alarm rate. For a pedestrian-safety tool recall is usually worth more
    than precision: a false alarm costs a short detour, a miss walks someone
    past a real hazard. Pick accordingly rather than blindly taking max F1.
    """
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required to evaluate")
    from torch.utils.data import DataLoader

    device = resolve_device("auto")
    model, class_names, saved_cfg = load_checkpoint(checkpoint, device=device, cfg=cfg)
    if cfg is None:
        valid = set(DetectionConfig().__dataclass_fields__)
        cfg = DetectionConfig(**{k: v for k, v in saved_cfg.items() if k in valid})

    ds = UCFCrimeClipDataset(
        val_records, cfg, train=False, clips_per_video=clips_per_video
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=cfg.num_workers)

    normal_idx = class_names.index(NORMAL_CLASS) if NORMAL_CLASS in class_names else -1
    probs_all: List[np.ndarray] = []
    true_all: List[int] = []

    model.eval()
    with torch.no_grad():
        for clips, labels in loader:
            logits = model(clips.to(device))
            probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
            true_all.extend(labels.numpy().tolist())

    if not probs_all:
        return []
    probs = np.concatenate(probs_all)
    y_true = np.array(true_all)
    is_crime_true = y_true != normal_idx

    # Score for "this clip shows a crime": the best non-Normal probability.
    crime_probs = probs.copy()
    if normal_idx >= 0:
        crime_probs[:, normal_idx] = -1.0
    crime_score = crime_probs.max(axis=1)

    rows: List[Dict[str, float]] = []
    for t in thresholds:
        pred_crime = crime_score >= t
        tp = int((pred_crime & is_crime_true).sum())
        fp = int((pred_crime & ~is_crime_true).sum())
        fn = int((~pred_crime & is_crime_true).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        rows.append({
            "threshold": float(t),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "alarm_rate": round(float(pred_crime.mean()), 4),
            "n_alarms": int(pred_crime.sum()),
            "n_clips": int(len(pred_crime)),
        })
    return rows


def _plot_confusion(cm: np.ndarray, class_names: Sequence[str], path: Path) -> None:
    """Row-normalised confusion matrix figure.

    Row-normalised, not raw counts: with an imbalanced test set a raw-count
    heatmap is dominated by the largest class and shows nothing about the rest.
    Normalising each row to sum to 1 turns every cell into "of the true X, what
    fraction were called Y", which is the question worth asking.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keep = [i for i in range(len(class_names)) if cm[i, :].sum() > 0]
    sub = cm[np.ix_(keep, keep)].astype(float)
    norm = sub / np.maximum(sub.sum(axis=1, keepdims=True), 1)
    names = [class_names[i] for i in keep]

    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(names), 0.9 + 0.55 * len(names)))
    im = ax.imshow(norm, cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)", fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            if norm[i, j] >= 0.01:
                ax.text(
                    j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=7,
                    color="white" if norm[i, j] > 0.55 else "black",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Gap N1: calibration on the validation split
# ---------------------------------------------------------------------------


def collect_logits(
    checkpoint: str | Path,
    records: Sequence[VideoRecord],
    cfg: Optional[DetectionConfig] = None,
    clips_per_video: int = 5,
    batch_size: int = 8,
):
    """Raw clip-level logits and labels, for fitting calibration offline."""
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required to collect logits")
    from torch.utils.data import DataLoader

    device = resolve_device("auto")
    model, class_names, saved_cfg = load_checkpoint(checkpoint, device=device, cfg=cfg)
    if cfg is None:
        valid = set(DetectionConfig().__dataclass_fields__)
        cfg = DetectionConfig(**{k: v for k, v in saved_cfg.items() if k in valid})
    ds = UCFCrimeClipDataset(records, cfg, train=False, clips_per_video=clips_per_video)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=cfg.num_workers)
    out_logits, out_labels = [], []
    model.eval()
    with torch.no_grad():
        for clips, labels in loader:
            out_logits.append(model(clips.to(device)).cpu().numpy())
            out_labels.append(labels.numpy())
    return (np.concatenate(out_logits), np.concatenate(out_labels),
            list(class_names))


def fit_calibration(
    checkpoint: str | Path,
    val_records: Sequence[VideoRecord],
    out_path: str | Path = "outputs/evaluation/calibration.json",
    clips_per_video: int = 5,
    batch_size: int = 8,
    smoothing: float = 1.0,
):
    """Temperature scaling + Dirichlet-smoothed confusion matrix (validation only).

    Thin wrapper: collects validation logits with the trained checkpoint and
    hands them to detection.calibration.fit_calibration, which does the maths
    without PyTorch.
    """
    from .calibration import fit_calibration as _fit

    logits, labels, class_names = collect_logits(
        checkpoint, val_records, clips_per_video=clips_per_video,
        batch_size=batch_size,
    )
    art = _fit(logits, labels, class_names, smoothing=smoothing,
               split_name="validation", out_path=out_path)
    # Also keep the VALIDATION logits: the soft-event Hawkes model calibrates
    # its mark likelihood ratio on fired validation clips (risk.soft_hawkes.
    # MarkModel.from_probs), which the confusion matrix alone cannot do.
    if out_path is not None:
        npz = Path(out_path).with_name("val_logits.npz")
        np.savez_compressed(npz, logits=logits, labels=labels,
                            class_names=np.array(class_names))
        print(f"Validation logits -> {npz}")
    m = art.metrics
    print(f"Temperature T = {art.temperature:.3f}  (n = {art.n_samples} clips)")
    print(f"ECE   {m['ece_before']:.4f} -> {m['ece_after']:.4f}")
    print(f"NLL   {m['nll_before']:.4f} -> {m['nll_after']:.4f}")
    print(f"Brier {m['brier_before']:.4f} -> {m['brier_after']:.4f}")
    print(f"Calibration -> {out_path}")
    return art


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--splits", required=True, help="splits.json written by train.py")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--clips-per-video", type=int, default=5)
    ap.add_argument("--out", default="outputs/evaluation")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--clip-bank", action="store_true",
                    help="write a ClipBank (per-clip probability vectors with "
                         "true labels) from --split test, for geo/benchmark.py")
    ap.add_argument("--calibration", default=None,
                    help="calibration.json whose temperature is applied to the "
                         "clip bank")
    ap.add_argument("--calibrate", action="store_true",
                    help="fit temperature + confusion matrix on --split "
                         "(must be 'val') instead of evaluating")
    args = ap.parse_args()

    splits = json.loads(Path(args.splits).read_text())
    if args.calibrate:
        if args.split != "val":
            raise SystemExit("--calibrate must use --split val (never test)")
        records = [VideoRecord.from_dict(d) for d in splits["val"]]
        fit_calibration(args.checkpoint, records,
                        out_path=Path(args.out) / "calibration.json",
                        clips_per_video=args.clips_per_video,
                        batch_size=args.batch_size)
        return 0
    if args.clip_bank:
        if args.split != "test":
            raise SystemExit("--clip-bank must use --split test (held-out clips)")
        from ..geo.benchmark import ClipBank
        from .calibration import CalibrationArtifact, softmax
        T = (CalibrationArtifact.load(args.calibration).temperature
             if args.calibration else 1.0)
        records = [VideoRecord.from_dict(d) for d in splits["test"]]
        logits, labels, names = collect_logits(
            args.checkpoint, records, clips_per_video=args.clips_per_video,
            batch_size=args.batch_size)
        bank = ClipBank.from_arrays(softmax(logits, T), labels, names,
                                    source_split="test")
        p = bank.save(Path(args.out) / "clip_bank_test.json")
        print(f"ClipBank ({len(labels)} clips, T={T:.3f}) -> {p}")
        return 0
    records = [VideoRecord.from_dict(d) for d in splits[args.split]]
    print(f"Evaluating on {len(records)} {args.split} videos\n")
    evaluate(
        args.checkpoint, records, clips_per_video=args.clips_per_video,
        out_dir=args.out, batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
