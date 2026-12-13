"""
UCF-Crime data loading.

--------------------------------------------------------------------------
THE THING TO UNDERSTAND ABOUT UCF-CRIME BEFORE YOU TRAIN ON IT
--------------------------------------------------------------------------
UCF-Crime is 1900 long, untrimmed surveillance videos. "Untrimmed" is the
important word. A 12-minute "Robbery" video is labelled Robbery, but the
robbery itself might occupy 8 seconds of it. The other 11 minutes 52 seconds
are an empty corridor -- visually identical to a Normal video, and labelled
Robbery.

This is a WEAKLY SUPERVISED problem: we have video-level labels but need
clip-level predictions. Cutting the video into clips and giving every clip its
parent video's label, which is what this loader does by default, means most
"Robbery" clips are mislabelled. That is not a bug in the code; it is the
nature of the dataset, and it is the single biggest limitation of any
straightforward UCF-Crime classifier. It must be stated in the report.

Three honest ways to handle it, in increasing order of effort:

  1. Accept the label noise (this loader's default). Modern networks are
     surprisingly robust to it, because the mislabelled clips look like Normal
     clips and are spread across every anomaly class -- so their gradients
     partly cancel rather than pointing anywhere consistent. You will get a
     working model with depressed accuracy on the anomaly classes.

  2. Bias sampling toward the middle of the video (`center_bias` below). Not
     principled, but in practice annotators start recording before an incident
     and stop after it, so the incident sits nearer the middle than the ends.
     A cheap improvement with no extra labelling.

  3. Multiple-instance learning: treat each video as a BAG of clips, and train
     so that the maximum anomaly score over the bag matches the video label.
     This is what the original UCF-Crime paper (Sultani et al., CVPR 2018)
     does, and it is the correct answer. It is also a bigger build. Section
     `MILBagSampler` at the end sketches the interface if you want to go there
     after the baseline works.

Whichever you choose, EVALUATE on the test split using UCF-Crime's official
temporal annotations, which give frame-level ground truth for the test videos.
Evaluating clip predictions against inherited video labels would measure your
model against known-wrong labels and report a number that means nothing.

--------------------------------------------------------------------------
THE SPLIT MUST BE BY VIDEO, NEVER BY CLIP
--------------------------------------------------------------------------
This is the mistake that silently ruins student projects. If you cut every
video into clips and then shuffle the clips into train/val/test, clips from
the SAME video -- often overlapping, near-identical frames -- land on both
sides of the split. The model can then recognise the video rather than the
crime, and your test accuracy will be enormous and completely fake.

`split_by_video` splits the video list first and only then generates clips.
There is no way to use this module and get that wrong, by design.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    Dataset = object  # type: ignore

from ..config import DetectionConfig
from ..taxonomy import CLASS_TO_INDEX, NORMAL_CLASS, UCF_CRIME_CLASSES
from .model import KINETICS_MEAN, KINETICS_STD

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------


@dataclass
class VideoRecord:
    """One source video (or one folder of extracted frames)."""

    path: str
    class_name: str
    n_frames: int
    is_frame_dir: bool = False

    @property
    def label(self) -> int:
        return CLASS_TO_INDEX[self.class_name]

    def to_dict(self) -> dict:
        return {
            "path": self.path, "class_name": self.class_name,
            "n_frames": self.n_frames, "is_frame_dir": self.is_frame_dir,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VideoRecord":
        return cls(**d)


def scan_dataset(
    root: str | Path,
    class_subset: Optional[Sequence[str]] = None,
    cache_path: Optional[str | Path] = None,
    min_frames: int = 16,
) -> List[VideoRecord]:
    """Index a UCF-Crime directory tree.

    Two layouts are supported, because the Kaggle mirrors use both:

        root/Assault/video001.mp4              <- video files
        root/Assault/video001/frame_0001.jpg   <- pre-extracted frames

    Counting frames requires opening every video, which is slow on a large
    dataset, so the result is cached to JSON. Delete the cache file after
    adding data.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    if cache_path and Path(cache_path).exists():
        with open(cache_path) as f:
            records = [VideoRecord.from_dict(d) for d in json.load(f)]
        if class_subset:
            allowed = set(class_subset)
            records = [r for r in records if r.class_name in allowed]
        return records

    allowed = set(class_subset) if class_subset else set(UCF_CRIME_CLASSES)
    records: List[VideoRecord] = []

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        class_name = _normalise_class_name(class_dir.name)
        if class_name is None:
            print(f"  [skip] '{class_dir.name}' is not a known UCF-Crime class")
            continue
        if class_name not in allowed:
            continue

        for item in sorted(class_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in VIDEO_SUFFIXES:
                n = _count_video_frames(item)
                if n >= min_frames:
                    records.append(
                        VideoRecord(str(item), class_name, n, is_frame_dir=False)
                    )
            elif item.is_dir():
                frames = [
                    p for p in item.iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES
                ]
                if len(frames) >= min_frames:
                    records.append(
                        VideoRecord(str(item), class_name, len(frames),
                                    is_frame_dir=True)
                    )

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump([r.to_dict() for r in records], f, indent=1)

    return records


def _normalise_class_name(raw: str) -> Optional[str]:
    """Map a folder name onto a taxonomy class, tolerating real-world naming.

    Mirrors of UCF-Crime use 'RoadAccidents', 'Road_Accidents', 'Roadaccidents'
    and 'NormalVideos' interchangeably. Matching loosely here is much better
    than silently dropping half the dataset because of an underscore.
    """
    key = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if key.startswith("normal"):
        return NORMAL_CLASS
    for cls in UCF_CRIME_CLASSES:
        if cls.lower() == key:
            return cls
    # Handle trailing digits, e.g. "Abuse028"
    stripped = key.rstrip("0123456789")
    for cls in UCF_CRIME_CLASSES:
        if cls.lower() == stripped:
            return cls
    return None


def _count_video_frames(path: Path) -> int:
    """Frame count via the container header, with a sanity floor.

    CAP_PROP_FRAME_COUNT reads metadata, which is fast but occasionally wrong
    or zero for some encoders. We accept the fast path and let the clip reader
    pad if it turns out to be an overestimate, rather than decoding every
    video twice at index time.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return max(n, 0)


def split_by_video(
    records: Sequence[VideoRecord],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[List[VideoRecord], List[VideoRecord], List[VideoRecord]]:
    """Stratified train/val/test split AT THE VIDEO LEVEL.

    Stratified so every class appears in every split in roughly its original
    proportion -- without that, a rare class like Shooting can end up absent
    from the test set, making its reported recall meaningless.

    See the module docstring for why splitting clips instead of videos would
    invalidate every number the project produces.
    """
    by_class: Dict[str, List[VideoRecord]] = defaultdict(list)
    for r in records:
        by_class[r.class_name].append(r)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for class_name, items in sorted(by_class.items()):
        items = sorted(items, key=lambda r: r.path)  # deterministic before shuffle
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * test_fraction))) if n >= 3 else 0
        n_val = max(1, int(round(n * val_fraction))) if n >= 3 else 0
        if n_test + n_val >= n:  # tiny class: keep at least one for training
            n_test = min(n_test, max(0, n - 2))
            n_val = min(n_val, max(0, n - 1 - n_test))
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])

    return train, val, test


def class_distribution(records: Sequence[VideoRecord]) -> Counter:
    return Counter(r.class_name for r in records)


def describe_split(name: str, records: Sequence[VideoRecord]) -> str:
    dist = class_distribution(records)
    total_frames = sum(r.n_frames for r in records)
    lines = [
        f"{name}: {len(records)} videos, {total_frames:,} frames "
        f"(~{total_frames / 30 / 3600:.1f} h at 30fps)"
    ]
    for cls, n in dist.most_common():
        lines.append(f"    {cls:<16} {n:>5}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Verification (no training, no torch, no model required)
# ---------------------------------------------------------------------------


@dataclass
class VerificationReport:
    """Everything you need to know before spending GPU hours on this data.

    Deliberately produced WITHOUT touching torch, a model, or a GPU -- this
    only opens video headers (via OpenCV) and reads directory listings, so it
    runs on a laptop in the time it takes to walk the directory tree.
    """

    root: str
    classes_found: List[str]
    unknown_folders: List[str]
    videos_per_class: Dict[str, int]
    total_videos: int
    corrupt_or_unreadable: List[str]
    too_short: List[Tuple[str, int]]  # (path, frame_count) below min_frames
    frame_dirs: int
    video_files: int
    train_n: int
    val_n: int
    test_n: int
    split_overlap_ok: bool

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "classes_found": self.classes_found,
            "unknown_folders": self.unknown_folders,
            "videos_per_class": self.videos_per_class,
            "total_videos": self.total_videos,
            "corrupt_or_unreadable": self.corrupt_or_unreadable,
            "too_short": self.too_short,
            "frame_dirs": self.frame_dirs,
            "video_files": self.video_files,
            "train_n": self.train_n,
            "val_n": self.val_n,
            "test_n": self.test_n,
            "split_overlap_ok": self.split_overlap_ok,
        }

    def print_report(self) -> None:
        print("=" * 74)
        print("UCF-CRIME DATASET VERIFICATION  (no model, no training, no GPU)")
        print("=" * 74)
        print(f"root                : {self.root}")
        print(f"classes found       : {len(self.classes_found)} "
              f"({', '.join(self.classes_found) if self.classes_found else '-'})")
        if self.unknown_folders:
            print(f"unrecognised folders: {', '.join(self.unknown_folders)} "
                  f"(skipped -- not a known UCF-Crime class name)")
        print(f"total usable videos : {self.total_videos} "
              f"({self.video_files} video files, {self.frame_dirs} frame directories)")
        print()
        print("videos per class:")
        if self.videos_per_class:
            width = max(len(c) for c in self.videos_per_class)
            for cls, n in sorted(self.videos_per_class.items(),
                                  key=lambda kv: -kv[1]):
                print(f"    {cls:<{width}}  {n:>5}")
        else:
            print("    (none found)")
        print()
        print(f"corrupt / unreadable: {len(self.corrupt_or_unreadable)}")
        for p in self.corrupt_or_unreadable[:20]:
            print(f"    [unreadable] {p}")
        if len(self.corrupt_or_unreadable) > 20:
            print(f"    ... and {len(self.corrupt_or_unreadable) - 20} more")
        print(f"too short (<min_frames): {len(self.too_short)}")
        for p, n in self.too_short[:20]:
            print(f"    [too short, {n} frames] {p}")
        if len(self.too_short) > 20:
            print(f"    ... and {len(self.too_short) - 20} more")
        print()
        print("train/val/test split -- BY ORIGINAL VIDEO, stratified by class:")
        print(f"    train: {self.train_n}   val: {self.val_n}   test: {self.test_n}")
        print(f"    no video appears in more than one split: "
              f"{'OK' if self.split_overlap_ok else 'FAILED -- this must never happen'}")
        print("=" * 74)
        if self.total_videos == 0:
            print("RESULT: NOT READY -- no usable videos found under this root.")
        elif self.corrupt_or_unreadable:
            print("RESULT: READY WITH WARNINGS -- some files could not be opened; "
                  "see the list above before training.")
        else:
            print("RESULT: READY -- directory structure and labels look correct.")
        print("=" * 74)


def _scan_dataset_raw(
    root: Path, class_subset: Optional[Sequence[str]], min_frames: int
) -> Tuple[List[VideoRecord], List[str], List[str], List[str], List[Tuple[str, int]]]:
    """Like scan_dataset, but never uses the cache and reports every problem.

    Returns (records, classes_found, unknown_folders, corrupt, too_short).
    Never raises on a bad individual file -- a broken video must not stop the
    whole verification run.
    """
    allowed = set(class_subset) if class_subset else set(UCF_CRIME_CLASSES)
    records: List[VideoRecord] = []
    classes_found: List[str] = []
    unknown_folders: List[str] = []
    corrupt: List[str] = []
    too_short: List[Tuple[str, int]] = []

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        class_name = _normalise_class_name(class_dir.name)
        if class_name is None:
            unknown_folders.append(class_dir.name)
            continue
        if class_name not in allowed:
            continue
        classes_found.append(class_name)

        for item in sorted(class_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in VIDEO_SUFFIXES:
                try:
                    n = _count_video_frames(item)
                except Exception:
                    n = 0
                if n == 0:
                    corrupt.append(str(item))
                elif n < min_frames:
                    too_short.append((str(item), n))
                else:
                    records.append(VideoRecord(str(item), class_name, n, is_frame_dir=False))
            elif item.is_dir():
                frames = [
                    p for p in item.iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES
                ]
                if len(frames) == 0:
                    corrupt.append(str(item))
                elif len(frames) < min_frames:
                    too_short.append((str(item), len(frames)))
                else:
                    records.append(
                        VideoRecord(str(item), class_name, len(frames), is_frame_dir=True)
                    )

    return records, sorted(set(classes_found)), unknown_folders, corrupt, too_short


def verify_dataset(
    root: str | Path,
    class_subset: Optional[Sequence[str]] = None,
    min_frames: int = 16,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> VerificationReport:
    """Check a UCF-Crime directory tree is ready to train on, WITHOUT training.

    Verifies:
      * the path exists and is readable
      * how many classes / videos were found, and per-class counts
      * which videos are corrupt or unreadable (OpenCV cannot open them, or
        they have zero decodable frames)
      * which videos are shorter than the minimum clip length
      * that folder names resolve to a known taxonomy class (see
        taxonomy.UCF_CRIME_CLASSES) and reports any that do not
      * that the train/val/test split is performed by ORIGINAL VIDEO
        (split_by_video), and that no video path appears in more than one
        split -- the single most important check before any training run
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist: {root}\n"
            "See README.md 'Dataset preparation' for where to place UCF-Crime."
        )
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root}")

    records, classes_found, unknown_folders, corrupt, too_short = _scan_dataset_raw(
        root, class_subset, min_frames
    )

    train, val, test = split_by_video(
        records, val_fraction=val_fraction, test_fraction=test_fraction, seed=seed
    )
    train_paths = {r.path for r in train}
    val_paths = {r.path for r in val}
    test_paths = {r.path for r in test}
    split_overlap_ok = not (
        (train_paths & val_paths) or (train_paths & test_paths) or (val_paths & test_paths)
    )

    videos_per_class = dict(class_distribution(records))
    video_files = sum(1 for r in records if not r.is_frame_dir)
    frame_dirs = sum(1 for r in records if r.is_frame_dir)

    return VerificationReport(
        root=str(root),
        classes_found=classes_found,
        unknown_folders=unknown_folders,
        videos_per_class=videos_per_class,
        total_videos=len(records),
        corrupt_or_unreadable=corrupt,
        too_short=too_short,
        frame_dirs=frame_dirs,
        video_files=video_files,
        train_n=len(train),
        val_n=len(val),
        test_n=len(test),
        split_overlap_ok=split_overlap_ok,
    )


def _verify_main() -> int:
    """CLI entry point: python -m pedsafe.detection.dataset --verify --data <path>

    Reads only the directory tree and video headers. No torch import is
    required for this to run, so it works even before installing torch.
    """
    import argparse

    ap = argparse.ArgumentParser(
        description="Verify a UCF-Crime dataset directory is ready to train on, "
                     "without training anything."
    )
    ap.add_argument(
        "--verify", action="store_true",
        help="run verification (the only supported mode of this CLI right now)",
    )
    ap.add_argument(
        "--data", default=None,
        help="UCF-Crime root directory, e.g. data/raw/UCF-Crime. "
             "Falls back to detection.dataset_root in --config if omitted.",
    )
    ap.add_argument("--config", default=None, help="path to a YAML config")
    ap.add_argument("--min-frames", type=int, default=16)
    ap.add_argument("--classes", nargs="*", default=None,
                     help="restrict to a subset, e.g. --classes Assault Fighting Normal")
    ap.add_argument("--json", default=None, help="also write the report to this JSON path")
    args = ap.parse_args()

    if not args.verify:
        ap.error("this CLI currently only supports --verify")

    from ..config import load_config

    full = load_config(args.config)
    data_root = args.data or full.detection.dataset_root
    if not data_root:
        ap.error(
            "no dataset root given: pass --data data/raw/UCF-Crime, or set "
            "detection.dataset_root in a config file passed via --config. "
            "See README.md 'Dataset preparation'."
        )

    try:
        report = verify_dataset(
            data_root,
            class_subset=args.classes,
            min_frames=args.min_frames,
            val_fraction=full.detection.val_fraction,
            test_fraction=full.detection.test_fraction,
            seed=full.detection.seed,
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"RESULT: NOT READY -- {exc}")
        return 1

    report.print_report()

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2))
        print(f"\nWrote {args.json}")

    return 0 if report.total_videos > 0 else 1


# ---------------------------------------------------------------------------
# Clip reading
# ---------------------------------------------------------------------------


def read_clip(
    record: VideoRecord, start: int, clip_len: int, stride: int
) -> np.ndarray:
    """Read `clip_len` frames beginning at `start`, taking every `stride`th.

    Returns uint8 RGB of shape (clip_len, H, W, 3). If the video ends early
    the last real frame is repeated, which is a gentler failure than raising:
    a short clip at the tail of a video is still perfectly good training data.
    """
    if record.is_frame_dir:
        return _read_clip_from_frames(Path(record.path), start, clip_len, stride)
    return _read_clip_from_video(Path(record.path), start, clip_len, stride)


def _read_clip_from_video(
    path: Path, start: int, clip_len: int, stride: int
) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start))
        frames: List[np.ndarray] = []
        needed = clip_len * stride
        for i in range(needed):
            ok, frame = cap.read()
            if not ok:
                break
            # Read every frame but keep every `stride`th. Seeking per frame
            # is far slower than decoding sequentially and discarding, because
            # inter-frame compression means a seek decodes back to a keyframe
            # anyway.
            if i % stride == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(frames) == clip_len:
                break
    finally:
        cap.release()

    return _pad_clip(frames, clip_len, path)


def _read_clip_from_frames(
    folder: Path, start: int, clip_len: int, stride: int
) -> np.ndarray:
    files = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    frames: List[np.ndarray] = []
    for k in range(clip_len):
        idx = start + k * stride
        if idx >= len(files):
            break
        img = cv2.imread(str(files[idx]))
        if img is None:
            break
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return _pad_clip(frames, clip_len, folder)


def _pad_clip(frames: List[np.ndarray], clip_len: int, src) -> np.ndarray:
    if not frames:
        raise IOError(f"No frames could be read from {src}")
    while len(frames) < clip_len:
        frames.append(frames[-1].copy())
    return np.stack(frames[:clip_len], axis=0)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


def transform_clip(
    clip: np.ndarray,
    size: int,
    train: bool,
    rng: Optional[random.Random] = None,
) -> np.ndarray:
    """Resize, crop, flip and normalise a clip.

    Returns float32 of shape (3, T, H, W) — channels first, as PyTorch's 3D
    convolutions expect.

    THE CRITICAL DETAIL: the random crop box and the flip decision are drawn
    ONCE and applied identically to every frame in the clip. Choosing them per
    frame would inject artificial motion -- the crop window would jitter frame
    to frame -- and a network whose entire job is reading motion would learn
    from that noise. This is a real and easy bug; it is why the random draws
    happen before the loop rather than inside it.
    """
    rng = rng or random
    t, h, w = clip.shape[0], clip.shape[1], clip.shape[2]

    # Resize the shorter side, leaving headroom for the crop.
    scale_target = int(size * 1.15)
    if h < w:
        new_h, new_w = scale_target, max(scale_target, int(w * scale_target / h))
    else:
        new_w, new_h = scale_target, max(scale_target, int(h * scale_target / w))

    if train:
        y0 = rng.randint(0, max(0, new_h - size))
        x0 = rng.randint(0, max(0, new_w - size))
        flip = rng.random() < 0.5
    else:
        y0 = max(0, (new_h - size) // 2)
        x0 = max(0, (new_w - size) // 2)
        flip = False

    out = np.empty((t, size, size, 3), dtype=np.float32)
    for i in range(t):
        frame = cv2.resize(clip[i], (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        frame = frame[y0:y0 + size, x0:x0 + size]
        if flip:
            frame = frame[:, ::-1]
        out[i] = frame

    out /= 255.0
    mean = np.array(KINETICS_MEAN, dtype=np.float32)
    std = np.array(KINETICS_STD, dtype=np.float32)
    out = (out - mean) / std

    # (T, H, W, C) -> (C, T, H, W)
    return np.ascontiguousarray(out.transpose(3, 0, 1, 2))


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class UCFCrimeClipDataset(Dataset):
    """Clips sampled from UCF-Crime videos.

    In training mode each __getitem__ samples a RANDOM clip from the video, so
    the same video contributes different clips across epochs -- free temporal
    augmentation from a dataset that badly needs it.

    In evaluation mode clip positions are fixed and evenly spaced, so results
    are reproducible and comparable between runs.
    """

    def __init__(
        self,
        records: Sequence[VideoRecord],
        cfg: Optional[DetectionConfig] = None,
        train: bool = True,
        clips_per_video: int = 1,
        center_bias: float = 0.0,
        seed: int = 0,
    ):
        if not _TORCH_AVAILABLE:  # pragma: no cover
            raise ImportError("PyTorch is required for UCFCrimeClipDataset")
        self.records = list(records)
        self.cfg = cfg or DetectionConfig()
        self.train = train
        self.clips_per_video = max(1, clips_per_video)
        # 0.0 = sample uniformly across the video.
        # 1.0 = always sample the exact middle.
        # See the module docstring: incidents in untrimmed videos sit nearer
        # the middle than the ends, so a mild bias raises the chance a clip
        # labelled "Robbery" actually contains the robbery.
        self.center_bias = min(max(center_bias, 0.0), 1.0)
        self.seed = seed
        self._span = self.cfg.clip_len * self.cfg.frame_stride

        if train:
            self._index = list(range(len(self.records)))
        else:
            self._index = [
                (i, k)
                for i in range(len(self.records))
                for k in range(self.clips_per_video)
            ]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int):
        if self.train:
            rec_idx = self._index[i]
            rng = random.Random((self.seed * 1_000_003 + i) & 0xFFFFFFFF)
            record = self.records[rec_idx]
            start = self._sample_start(record, rng)
        else:
            rec_idx, k = self._index[i]
            rng = random.Random(0)
            record = self.records[rec_idx]
            start = self._even_start(record, k)

        clip = read_clip(
            record, start, self.cfg.clip_len, self.cfg.frame_stride
        )
        arr = transform_clip(clip, self.cfg.frame_size, self.train, rng)
        return torch.from_numpy(arr), record.label

    def _sample_start(self, record: VideoRecord, rng: random.Random) -> int:
        latest = max(0, record.n_frames - self._span)
        if latest == 0:
            return 0
        if self.center_bias <= 0.0:
            return rng.randint(0, latest)
        centre = latest / 2.0
        uniform = rng.uniform(0, latest)
        return int(round(centre * self.center_bias + uniform * (1 - self.center_bias)))

    def _even_start(self, record: VideoRecord, k: int) -> int:
        latest = max(0, record.n_frames - self._span)
        if latest == 0 or self.clips_per_video == 1:
            return latest // 2  # a single eval clip comes from the middle
        return int(round(k * latest / (self.clips_per_video - 1)))


def class_weights(
    records: Sequence[VideoRecord], class_names: Sequence[str]
) -> "torch.Tensor":
    """Inverse-frequency weights for the loss.

    UCF-Crime is severely imbalanced -- Normal has an order of magnitude more
    material than Shooting. Untreated, the cheapest way for the network to cut
    its loss is to predict Normal for everything, which scores well on
    accuracy and is useless for detecting crime. Weighting each class by the
    inverse of its frequency makes a missed Shooting cost proportionally more
    than a missed Normal.

    Weights are normalised to mean 1 so that changing the balancing scheme
    does not silently change the effective learning rate.
    """
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required for class_weights")
    counts = Counter(r.class_name for r in records)
    raw = []
    for name in class_names:
        c = counts.get(name, 0)
        raw.append(0.0 if c == 0 else 1.0 / c)
    arr = np.array(raw, dtype=np.float32)
    present = arr > 0
    if present.any():
        arr[present] = arr[present] / arr[present].mean()
    return torch.from_numpy(arr)


def balanced_sampler(
    records: Sequence[VideoRecord], class_names: Sequence[str]
) -> "WeightedRandomSampler":
    """Alternative to loss weighting: oversample rare classes instead.

    Sampling and loss weighting solve the same problem from opposite ends.
    Oversampling shows the network more rare-class examples (and more of the
    same rare examples, so it can overfit them); loss weighting shows the true
    distribution but makes rare mistakes cost more. Use one or the other, not
    both -- together they double-count the correction.
    """
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required for balanced_sampler")
    counts = Counter(r.class_name for r in records)
    weights = [1.0 / max(counts[r.class_name], 1) for r in records]
    return WeightedRandomSampler(weights, num_samples=len(records), replacement=True)


def make_loaders(
    train_records: Sequence[VideoRecord],
    val_records: Sequence[VideoRecord],
    cfg: Optional[DetectionConfig] = None,
    center_bias: float = 0.25,
    val_clips_per_video: int = 3,
    use_sampler: bool = False,
):
    """Build the training and validation DataLoaders."""
    if not _TORCH_AVAILABLE:  # pragma: no cover
        raise ImportError("PyTorch is required for make_loaders")
    cfg = cfg or DetectionConfig()

    train_ds = UCFCrimeClipDataset(
        train_records, cfg, train=True, center_bias=center_bias, seed=cfg.seed
    )
    val_ds = UCFCrimeClipDataset(
        val_records, cfg, train=False, clips_per_video=val_clips_per_video
    )

    sampler = (
        balanced_sampler(train_records, UCF_CRIME_CLASSES) if use_sampler else None
    )
    # Pinned memory speeds up the host-to-GPU copy, but does nothing without a
    # GPU and makes PyTorch emit a warning on every run. Only ask for it when
    # it can actually help.
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=True,  # a batch of 1 breaks BatchNorm's variance estimate
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Extension point
# ---------------------------------------------------------------------------


class MILBagSampler:  # pragma: no cover
    """SKETCH: multiple-instance learning, the principled fix for label noise.

    Not implemented -- this is the interface to build against once the
    baseline classifier works, so you can see where it plugs in.

    The idea, from Sultani et al. (CVPR 2018): stop pretending each clip has
    a label. Treat a video as a bag of clips and train on the assumption that
    an anomalous video contains AT LEAST ONE anomalous clip while a normal
    video contains NONE. The ranking loss then pushes

        max over clips of score(anomaly video) > max over clips of score(normal video)

    so the network is never told which clip is the anomalous one -- it has to
    work that out, which is exactly the information the dataset lacks and the
    reason this approach beats naive clip labelling.

    Implementing it requires: a bag-level batch (all clips of one video), a
    scoring head that outputs one anomaly score per clip, and the ranking loss
    with its smoothness and sparsity regularisers over the score sequence.
    """

    def __init__(self, *_, **__):
        raise NotImplementedError(
            "MILBagSampler is a documented extension point, not an "
            "implementation. See the class docstring for the design."
        )


if __name__ == "__main__":
    raise SystemExit(_verify_main())
