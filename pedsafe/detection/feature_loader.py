"""
Loading PRE-EXTRACTED features for the Random Forest baselines.

--------------------------------------------------------------------------
WHY THIS FILE EXISTS
--------------------------------------------------------------------------
Random Forest cannot consume raw video. It needs one fixed-length numeric
vector per video (or per clip). Several Kaggle mirrors of UCF-Crime ship
pre-extracted CNN features alongside the raw videos -- typically Inception
(2D, usually per-frame) and C3D (3D, usually already per-clip) -- precisely
so people can train classical classifiers without decoding video or owning
a GPU.

This loader does NOT know your mirror's exact on-disk format in advance --
different uploads of this dataset store features as .npy, whitespace/comma
separated .txt, or .mat, sometimes one file per video and sometimes one
folder of per-frame files per video, with inconsistent naming relative to
the raw video files (e.g. `Assault001_x264.mp4` vs a feature file named
`Assault001_x264A_features.txt` vs a folder `Assault001/`). Rather than
guess and silently produce wrong pairings, this module:

  1. Scans whatever is actually there and reports it (`--verify`), the same
     discipline as detection/dataset.py's own --verify.
  2. Matches feature files to VideoRecords by NORMALISED STEM (loose,
     tolerant of trailing camera-take letters and common suffixes), and
     reports match/no-match counts explicitly rather than assuming 100%.
  3. Refuses to guess a vector's meaning across an inconsistent
     dimensionality within one class -- it reports the mismatch instead of
     silently padding or truncating.

Run `python -m pedsafe.detection.feature_loader --verify ...` BEFORE
`random_forest.py --train` for exactly this reason: confirm the match rate
and dimensionality are sane on your actual mirror first.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .dataset import VideoRecord, _normalise_class_name

FEATURE_FILE_SUFFIXES = {".npy", ".txt", ".csv", ".mat"}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass
class FeatureRecord:
    """One video's (or one clip's) pre-extracted feature source.

    `paths` is a list because per-frame layouts store one file per frame --
    all of them get pooled into a single vector at load time.
    """

    video_id: str  # normalised stem, used for matching to VideoRecord
    class_name: str
    paths: List[str]
    feature_type: str  # "inception" | "c3d"
    is_per_frame: bool = False

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id, "class_name": self.class_name,
            "paths": self.paths, "feature_type": self.feature_type,
            "is_per_frame": self.is_per_frame,
        }


def _normalise_video_id(raw: str) -> str:
    """Strip common UCF-Crime naming noise so files can be matched loosely.

    Real examples seen across mirrors of this dataset: 'Assault001_x264',
    'Assault001_x264A', 'Assault001_x264_C', 'Assault001'. This keeps the
    class name + numeric id and drops encoder/camera-take suffixes, so all
    of the above normalise to 'assault001'.
    """
    key = raw.strip().lower()
    for junk in ("_x264a", "_x264_c", "_x264b", "_x264"):
        key = key.replace(junk, "")
    key = key.replace("_features", "").replace("-features", "")
    key = key.replace("_c3d", "").replace("_inception", "")
    key = key.rstrip("_-")
    return key


# ---------------------------------------------------------------------------
# Generic vector loading -- format is NOT assumed, it is detected per file
# ---------------------------------------------------------------------------


def load_feature_vector(path: str | Path) -> np.ndarray:
    """Load one file into a 1-D (or 2-D, for per-frame-in-one-file) array.

    Tries, in order: .npy, whitespace/comma-delimited text, .mat (first
    array-like value found). Raises ValueError with the path named if none
    work, rather than silently returning zeros -- a silently-wrong feature
    vector is worse than a loud crash here.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
        return np.asarray(arr, dtype=np.float64)

    if suffix in (".txt", ".csv"):
        text = path.read_text().strip()
        if not text:
            raise ValueError(f"Empty feature file: {path}")
        delimiter = "," if "," in text.splitlines()[0] else None
        arr = np.loadtxt(path.as_posix(), delimiter=delimiter)
        return np.asarray(arr, dtype=np.float64)

    if suffix == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Reading .mat feature files requires scipy: "
                "pip install scipy"
            ) from exc
        mat = loadmat(path)
        candidates = [
            v for k, v in mat.items()
            if not k.startswith("__") and isinstance(v, np.ndarray)
        ]
        if not candidates:
            raise ValueError(f"No array found inside .mat file: {path}")
        # Largest array is almost always the actual feature data; header
        # arrays (version, globals) are tiny by comparison.
        arr = max(candidates, key=lambda a: a.size)
        return np.asarray(arr, dtype=np.float64).squeeze()

    raise ValueError(
        f"Unrecognised feature file format '{suffix}' for {path}. "
        f"Supported: {sorted(FEATURE_FILE_SUFFIXES)}"
    )


def pool_frames(vectors: Sequence[np.ndarray], method: str = "mean") -> np.ndarray:
    """Collapse a list/stack of per-frame vectors into one fixed-length vector."""
    stacked = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors])
    if method == "mean":
        return stacked.mean(axis=0)
    if method == "max":
        return stacked.max(axis=0)
    raise ValueError(f"Unknown frame_pooling '{method}'. Expected 'mean' or 'max'.")


def load_record_vector(record: FeatureRecord, frame_pooling: str = "mean") -> np.ndarray:
    """Load one FeatureRecord as a single fixed-length vector.

    Handles three cases: one file holding one vector, one file holding a
    frames x dims matrix (pooled here), or many per-frame files (loaded and
    pooled).
    """
    if len(record.paths) == 1 and not record.is_per_frame:
        vec = load_feature_vector(record.paths[0])
        if vec.ndim == 1:
            return vec
        if vec.ndim == 2:
            # A single file holding (frames, dims) -- pool across frames.
            return pool_frames(list(vec), method=frame_pooling)
        raise ValueError(
            f"Feature file {record.paths[0]} has unexpected shape {vec.shape} "
            "(expected 1-D or 2-D)"
        )

    vectors = [load_feature_vector(p) for p in record.paths]
    return pool_frames(vectors, method=frame_pooling)


# ---------------------------------------------------------------------------
# Scanning a feature root (mirrors dataset.py::scan_dataset's structure)
# ---------------------------------------------------------------------------


def scan_feature_root(
    root: str | Path,
    feature_type: str,
    class_subset: Optional[Sequence[str]] = None,
) -> List[FeatureRecord]:
    """Index a feature directory tree.

    Supports the same two layouts dataset.py's scan_dataset supports for raw
    video, applied to feature files instead:

        root/Assault/Assault001_x264_features.npy   <- one file per video
        root/Assault/Assault001_x264/frame_0001.txt  <- per-frame files
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Feature root does not exist: {root}")

    from ..taxonomy import UCF_CRIME_CLASSES

    allowed = set(class_subset) if class_subset else set(UCF_CRIME_CLASSES)
    records: List[FeatureRecord] = []

    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        class_name = _normalise_class_name(class_dir.name)
        if class_name is None or class_name not in allowed:
            continue

        for item in sorted(class_dir.iterdir()):
            if item.is_file() and item.suffix.lower() in FEATURE_FILE_SUFFIXES:
                vid = _normalise_video_id(item.stem)
                records.append(FeatureRecord(
                    video_id=vid, class_name=class_name,
                    paths=[str(item)], feature_type=feature_type,
                    is_per_frame=False,
                ))
            elif item.is_dir():
                frame_files = sorted(
                    p for p in item.iterdir()
                    if p.suffix.lower() in FEATURE_FILE_SUFFIXES
                )
                if frame_files:
                    vid = _normalise_video_id(item.name)
                    records.append(FeatureRecord(
                        video_id=vid, class_name=class_name,
                        paths=[str(p) for p in frame_files],
                        feature_type=feature_type, is_per_frame=True,
                    ))

    return records


# ---------------------------------------------------------------------------
# Matching feature records to the video-level train/val/test split
# ---------------------------------------------------------------------------


@dataclass
class MatchReport:
    feature_type: str
    n_videos: int
    n_features: int
    n_matched: int
    unmatched_videos: List[str] = field(default_factory=list)
    unmatched_features: List[str] = field(default_factory=list)
    dimension_by_class: Dict[str, List[int]] = field(default_factory=dict)
    dimension_conflicts: Dict[str, List[int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "feature_type": self.feature_type, "n_videos": self.n_videos,
            "n_features": self.n_features, "n_matched": self.n_matched,
            "match_rate": self.n_matched / self.n_videos if self.n_videos else 0.0,
            "unmatched_videos": self.unmatched_videos,
            "unmatched_features": self.unmatched_features,
            "dimension_conflicts": self.dimension_conflicts,
        }

    def print_report(self) -> None:
        rate = self.n_matched / self.n_videos if self.n_videos else 0.0
        print(f"--- {self.feature_type} ---")
        print(f"  videos scanned    : {self.n_videos}")
        print(f"  feature records   : {self.n_features}")
        print(f"  matched to a video: {self.n_matched}  ({rate:.1%})")
        if self.unmatched_videos:
            print(f"  videos with NO feature file: {len(self.unmatched_videos)}")
            for v in self.unmatched_videos[:10]:
                print(f"      [no feature] {v}")
            if len(self.unmatched_videos) > 10:
                print(f"      ... and {len(self.unmatched_videos) - 10} more")
        if self.unmatched_features:
            print(f"  feature files with NO matching video: {len(self.unmatched_features)}")
            for f in self.unmatched_features[:10]:
                print(f"      [orphan feature] {f}")
            if len(self.unmatched_features) > 10:
                print(f"      ... and {len(self.unmatched_features) - 10} more")
        if self.dimension_conflicts:
            print("  ! dimension is NOT consistent within these classes "
                  "(likely two different feature extractors mixed together):")
            for cls, dims in self.dimension_conflicts.items():
                print(f"      {cls}: dimensions seen = {sorted(set(dims))}")
        if rate < 0.5:
            print("  WARNING: less than half of videos matched a feature file. "
                  "Check _normalise_video_id() against your mirror's actual "
                  "naming before trusting any Random Forest result from this.")


def match_features_to_videos(
    video_records: Sequence[VideoRecord],
    feature_records: Sequence[FeatureRecord],
    frame_pooling: str = "mean",
    check_dimensions: bool = True,
) -> Tuple[Dict[str, Tuple[VideoRecord, FeatureRecord]], MatchReport]:
    """Pair each VideoRecord with its FeatureRecord by normalised video id.

    Returns (matched_by_video_id, report). Loading vectors just to check
    dimensionality is the only expensive part; `check_dimensions=False`
    skips it for a fast structural check.
    """
    feat_by_id: Dict[str, FeatureRecord] = {}
    for fr in feature_records:
        feat_by_id[fr.video_id] = fr  # last one wins; duplicates are rare

    matched: Dict[str, Tuple[VideoRecord, FeatureRecord]] = {}
    unmatched_videos: List[str] = []
    dims_by_class: Dict[str, List[int]] = defaultdict(list)

    video_ids_seen = set()
    for vr in video_records:
        vid = _normalise_video_id(Path(vr.path).stem)
        video_ids_seen.add(vid)
        fr = feat_by_id.get(vid)
        if fr is None:
            unmatched_videos.append(vr.path)
            continue
        matched[vid] = (vr, fr)
        if check_dimensions:
            try:
                vec = load_record_vector(fr, frame_pooling=frame_pooling)
                dims_by_class[vr.class_name].append(int(vec.shape[-1]))
            except Exception as exc:  # noqa: BLE001 -- report, don't crash the scan
                print(f"  [warn] could not load features for {vr.path}: {exc}")

    unmatched_features = [
        fr.paths[0] for fid, fr in feat_by_id.items() if fid not in video_ids_seen
    ]

    conflicts = {
        cls: dims for cls, dims in dims_by_class.items() if len(set(dims)) > 1
    }

    report = MatchReport(
        feature_type=feature_records[0].feature_type if feature_records else "unknown",
        n_videos=len(video_records),
        n_features=len(feature_records),
        n_matched=len(matched),
        unmatched_videos=unmatched_videos,
        unmatched_features=unmatched_features,
        dimension_by_class=dict(dims_by_class),
        dimension_conflicts=conflicts,
    )
    return matched, report


def build_feature_matrix(
    matched: Dict[str, Tuple[VideoRecord, FeatureRecord]],
    frame_pooling: str = "mean",
) -> Tuple[np.ndarray, List[str], List[str]]:
    """(X, class_names, video_ids) for every matched video, in a stable order."""
    from ..taxonomy import CLASS_TO_INDEX  # noqa: F401  (kept for callers that need it)

    ids = sorted(matched.keys())
    vectors: List[np.ndarray] = []
    classes: List[str] = []
    for vid in ids:
        vr, fr = matched[vid]
        vectors.append(load_record_vector(fr, frame_pooling=frame_pooling))
        classes.append(vr.class_name)
    X = np.vstack(vectors) if vectors else np.zeros((0, 0))
    return X, classes, ids


# ---------------------------------------------------------------------------
# CLI: --verify only. No training happens here.
# ---------------------------------------------------------------------------


def _verify_main() -> int:
    import argparse

    from .dataset import scan_dataset, split_by_video

    ap = argparse.ArgumentParser(
        description="Verify pre-extracted feature files match the UCF-Crime "
                     "videos, WITHOUT training a Random Forest."
    )
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--data", default=None, help="UCF-Crime video root")
    ap.add_argument("--inception-root", default=None)
    ap.add_argument("--c3d-root", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-frames", type=int, default=16)
    ap.add_argument("--frame-pooling", default="mean", choices=["mean", "max"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if not args.verify:
        ap.error("this CLI currently only supports --verify")

    from ..config import load_config

    full = load_config(args.config)
    data_root = args.data or full.detection.dataset_root
    inception_root = args.inception_root or full.random_forest.inception_root
    c3d_root = args.c3d_root or full.random_forest.c3d_root

    if not data_root:
        ap.error("no --data given and detection.dataset_root is not set in --config")
    if not inception_root and not c3d_root:
        ap.error("give at least one of --inception-root / --c3d-root")

    video_records = scan_dataset(data_root, min_frames=args.min_frames)
    train, val, test = split_by_video(
        video_records,
        val_fraction=full.detection.val_fraction,
        test_fraction=full.detection.test_fraction,
        seed=full.detection.seed,
    )
    print(f"Video split (from --data): train {len(train)}  val {len(val)}  "
          f"test {len(test)}  (total {len(video_records)})\n")

    reports = []
    for feature_type, root in (("inception", inception_root), ("c3d", c3d_root)):
        if not root:
            continue
        try:
            feats = scan_feature_root(root, feature_type)
        except FileNotFoundError as exc:
            print(f"--- {feature_type} ---\n  RESULT: NOT READY -- {exc}\n")
            continue
        _, report = match_features_to_videos(
            video_records, feats, frame_pooling=args.frame_pooling
        )
        report.print_report()
        print()
        reports.append(report)

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps([r.to_dict() for r in reports], indent=2)
        )
        print(f"Wrote {args.json}")

    return 0 if reports and all(r.n_matched > 0 for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(_verify_main())
