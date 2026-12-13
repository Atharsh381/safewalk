"""
Training the 3D-CNN on UCF-Crime.

Run it:

    python -m pedsafe.detection.train --data data/raw/UCF_Crime --epochs 15

Design decisions that matter more than the loop itself:

SELECT THE BEST CHECKPOINT ON MACRO-F1, NOT ACCURACY.
    With UCF-Crime's imbalance, a model that predicts "Normal" for every clip
    can score 60%+ accuracy while detecting zero crimes. Accuracy would
    happily select that model as the best one. Macro-F1 averages F1 over
    classes with equal weight, so a class the model never predicts drags the
    score to the floor regardless of how common the others are. It is the
    metric that matches what we actually want.

WARM UP THE HEAD BEFORE UNFREEZING THE BACKBONE.
    The classification head starts random, so its first gradients are large
    and meaningless. Letting those flow into the pretrained backbone
    immediately degrades features that took 240,000 Kinetics clips to learn.
    One epoch with the backbone frozen lets the head reach a sane state first.

COSINE LEARNING-RATE DECAY.
    Large steps early to move away from the initialisation, small steps late
    to settle into a minimum instead of bouncing around it. One schedule, no
    tuning, works reliably.

MIXED PRECISION.
    3D convolutions are memory-hungry. Running most operations in fp16 roughly
    halves activation memory and is 1.5-2x faster on any modern NVIDIA GPU,
    letting you use a batch size that actually trains. The gradient scaler
    prevents small fp16 gradients from underflowing to zero.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

from ..config import Config, DetectionConfig, load_config
from ..taxonomy import UCF_CRIME_CLASSES
from .dataset import (
    VideoRecord,
    class_weights,
    describe_split,
    make_loaders,
    scan_dataset,
    split_by_video,
)
from .model import (
    build_model,
    describe,
    parameter_groups,
    resolve_device,
    save_checkpoint,
    set_backbone_trainable,
)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean F1 across classes. See the module docstring."""
    f1s = []
    for c in range(n_classes):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn == 0:
            continue  # class absent from this split entirely; skip, don't score 0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(
            0.0 if precision + recall == 0
            else 2 * precision * recall / (precision + recall)
        )
    return float(np.mean(f1s)) if f1s else 0.0


def _make_scaler(enabled: bool):
    """Gradient scaler, tolerating both the old and new PyTorch AMP APIs.

    `torch.amp.GradScaler("cuda")` is the current spelling; `torch.cuda.amp.
    GradScaler()` is what versions before 2.4 expect. Colab and Kaggle move
    their preinstalled PyTorch without warning, so handling both here is
    cheaper than a support question six weeks from now.
    """
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):  # pragma: no cover
        return torch.cuda.amp.GradScaler()


def run_epoch(
    model, loader, device, criterion, optimizer=None, scaler=None,
    log_every: int = 20, epoch_label: str = "",
) -> Dict[str, float]:
    """One pass over a loader. Training if `optimizer` is given, else eval."""
    training = optimizer is not None
    model.train(training)

    total_loss, n_seen = 0.0, 0
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    started = time.time()

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for step, (clips, labels) in enumerate(loader):
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            use_amp = scaler is not None and device.type == "cuda"
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(clips)
                loss = criterion(logits, labels)

            if training:
                if use_amp:
                    scaler.scale(loss).backward()
                    # Unscale before clipping, or the threshold would be
                    # applied to artificially inflated gradients.
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            n_seen += bs
            all_true.append(labels.detach().cpu().numpy())
            all_pred.append(logits.detach().argmax(1).cpu().numpy())

            if training and log_every and step % log_every == 0:
                done = step + 1
                rate = done / max(time.time() - started, 1e-9)
                print(
                    f"    {epoch_label} step {done}/{len(loader)} "
                    f"loss {total_loss / max(n_seen, 1):.4f} "
                    f"({rate:.2f} it/s)",
                    flush=True,
                )

    y_true = np.concatenate(all_true) if all_true else np.array([])
    y_pred = np.concatenate(all_pred) if all_pred else np.array([])
    return {
        "loss": total_loss / max(n_seen, 1),
        "accuracy": float((y_true == y_pred).mean()) if y_true.size else 0.0,
        "macro_f1": macro_f1(y_true, y_pred, len(UCF_CRIME_CLASSES))
        if y_true.size else 0.0,
        "seconds": time.time() - started,
        "n": n_seen,
    }


def train(
    data_root: str | Path,
    cfg: Optional[DetectionConfig] = None,
    out_dir: str | Path = "outputs/models",
    class_subset: Optional[Sequence[str]] = None,
    center_bias: float = 0.25,
    resume: Optional[str] = None,
) -> Dict:
    """Full training run. Returns the history dict."""
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required to train. See model.py.")
    cfg = cfg or DetectionConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # -- data -------------------------------------------------------------
    print(f"Indexing {data_root} ...")
    records = scan_dataset(
        data_root,
        class_subset=class_subset or cfg.class_subset,
        cache_path=Path(out_dir) / "dataset_index.json",
    )
    if not records:
        raise RuntimeError(
            f"No videos found under {data_root}. Expected a layout like\n"
            f"  {data_root}/Assault/video001.mp4\n"
            f"  {data_root}/Normal/video002.mp4"
        )
    print(f"Found {len(records)} videos")

    train_recs, val_recs, test_recs = split_by_video(
        records, cfg.val_fraction, cfg.test_fraction, seed=cfg.seed
    )
    return train_from_records(
        train_recs, val_recs, test_recs, cfg=cfg, out_dir=out_dir,
        center_bias=center_bias, resume=resume,
    )


def train_from_records(
    train_recs: Sequence[VideoRecord],
    val_recs: Sequence[VideoRecord],
    test_recs: Sequence[VideoRecord],
    cfg: Optional[DetectionConfig] = None,
    out_dir: str | Path = "outputs/models",
    center_bias: float = 0.25,
    resume: Optional[str] = None,
) -> Dict:
    """Train on splits you have already made yourself.

    Use this when you need control over the split -- a dataset that ships its
    own Train/Test folders, a custom class subset, or a notebook that wants to
    show the split before training on it. `train()` is the convenience wrapper
    that scans a directory and splits it for you, then calls this.
    """
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required to train. See model.py.")
    cfg = cfg or DetectionConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print()
    print(describe_split("train", train_recs))
    print(describe_split("val", val_recs))
    print(describe_split("test", test_recs))

    # The test split is written out and NEVER touched during training. It is
    # read only once, by evaluate.py, at the very end. Looking at it to make
    # decisions -- even by choosing when to stop -- turns it into a second
    # validation set and inflates every number reported from it.
    split_path = out_dir / "splits.json"
    split_path.write_text(
        json.dumps(
            {
                "train": [r.to_dict() for r in train_recs],
                "val": [r.to_dict() for r in val_recs],
                "test": [r.to_dict() for r in test_recs],
            },
            indent=1,
        )
    )
    print(f"\nSplits saved to {split_path} (test split is untouched until evaluation)")

    train_loader, val_loader = make_loaders(
        train_recs, val_recs, cfg, center_bias=center_bias
    )

    # -- model ------------------------------------------------------------
    device = resolve_device(cfg.device)
    model = build_model(cfg).to(device)
    print(f"\n{describe(model, cfg)}")
    print(f"  device : {device}")

    if resume:
        payload = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        print(f"  resumed from {resume}")

    weights = (
        class_weights(train_recs, UCF_CRIME_CLASSES).to(device)
        if cfg.class_balanced_loss else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weights, label_smoothing=cfg.label_smoothing
    )

    set_backbone_trainable(model, cfg.freeze_backbone_epochs <= 0)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, cfg), weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1)
    )
    scaler = _make_scaler(cfg.mixed_precision and device.type == "cuda")

    # -- loop -------------------------------------------------------------
    history = {"train": [], "val": [], "config": asdict(cfg)}
    best_f1, best_epoch = -1.0, -1
    best_path = out_dir / "best.pt"

    for epoch in range(cfg.epochs):
        if epoch == cfg.freeze_backbone_epochs and cfg.freeze_backbone_epochs > 0:
            print("\n  -> unfreezing backbone")
            set_backbone_trainable(model, True)
            optimizer = torch.optim.AdamW(
                parameter_groups(model, cfg), weight_decay=cfg.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(cfg.epochs - epoch, 1)
            )

        print(f"\nEpoch {epoch + 1}/{cfg.epochs}")
        tr = run_epoch(
            model, train_loader, device, criterion, optimizer, scaler,
            epoch_label=f"[{epoch + 1}]",
        )
        va = run_epoch(model, val_loader, device, criterion)
        scheduler.step()

        history["train"].append(tr)
        history["val"].append(va)
        print(
            f"  train  loss {tr['loss']:.4f}  acc {tr['accuracy']:.3f}  "
            f"macroF1 {tr['macro_f1']:.3f}  ({tr['seconds']:.0f}s)"
        )
        print(
            f"  val    loss {va['loss']:.4f}  acc {va['accuracy']:.3f}  "
            f"macroF1 {va['macro_f1']:.3f}"
        )

        if va["macro_f1"] > best_f1:
            best_f1, best_epoch = va["macro_f1"], epoch
            save_checkpoint(
                best_path, model, cfg, UCF_CRIME_CLASSES,
                extra={"val_macro_f1": best_f1, "epoch": epoch},
            )
            print(f"  ** new best (macroF1 {best_f1:.3f}) -> {best_path}")

    save_checkpoint(out_dir / "last.pt", model, cfg, UCF_CRIME_CLASSES,
                    extra={"epoch": cfg.epochs - 1})
    history["best"] = {"macro_f1": best_f1, "epoch": best_epoch}
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(
        f"\nDone. Best val macro-F1 {best_f1:.3f} at epoch {best_epoch + 1}.\n"
        f"Checkpoint: {best_path}\n"
        f"Next: python -m pedsafe.detection.evaluate "
        f"--checkpoint {best_path} --splits {split_path}"
    )
    return history


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data", default=None,
        help="UCF-Crime root directory (e.g. data/raw/UCF-Crime). "
             "Overrides detection.dataset_root in --config if both are given. "
             "One of the two is required.",
    )
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/models")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--backbone", default=None,
                    choices=["r3d_18", "mc3_18", "r2plus1d_18"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument(
        "--no-pretrained", action="store_true",
        help="train from scratch instead of fine-tuning Kinetics-400 weights. "
             "Expect much worse results — use for offline pipeline checks, or "
             "as a deliberate ablation quantifying what transfer learning buys.",
    )
    ap.add_argument("--center-bias", type=float, default=0.25)
    ap.add_argument("--classes", nargs="*", default=None,
                    help="restrict to a subset, e.g. --classes Assault Fighting Normal")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    full: Config = load_config(args.config)
    cfg = full.detection

    data_root = args.data or cfg.dataset_root
    if not data_root:
        raise SystemExit(
            "No dataset root given. Either:\n"
            "  --data data/raw/UCF-Crime\n"
            "or set detection.dataset_root in a config file passed via --config.\n"
            "See README.md 'Dataset preparation' for the expected directory layout."
        )

    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.backbone is not None:
        cfg.backbone = args.backbone
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.workers is not None:
        cfg.num_workers = args.workers
    if args.no_pretrained:
        cfg.pretrained = False
        print(
            "!! Training from scratch (--no-pretrained). Results will be far "
            "worse than fine-tuning. See README section 5.\n"
        )

    train(
        data_root, cfg, out_dir=args.out,
        class_subset=args.classes, center_bias=args.center_bias,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
