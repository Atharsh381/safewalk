"""
DBSCAN over VIDEO FEATURE VECTORS -- unsupervised grouping / anomaly flagging.

--------------------------------------------------------------------------
A DIFFERENT JOB FROM risk/clustering.py's DBSCAN
--------------------------------------------------------------------------
risk/clustering.py clusters camera LOCATIONS in physical space to find
spatial hotspots. This module clusters VIDEO FEATURE VECTORS (the same
Inception/C3D features the Random Forest baselines use) in feature space,
completely independent of location, time, or the UCF-Crime labels
themselves. The two are unrelated except for sharing the name "DBSCAN" --
do not conflate them.

WHAT THIS ANSWERS
--------------------------------------------------------------------------
Run WITHOUT looking at labels at all: do the videos separate into natural
groupings on their own? DBSCAN's "noise" points -- videos that do not fit
densely into any group -- are reported as candidate anomalies. Labels are
only used AFTERWARDS, purely for an inspection report (e.g. "cluster 3 is
94% Fighting videos"), never fed into the clustering itself. This is the
honest way to ask "does this feature space have real structure", as
opposed to training a supervised classifier and quietly hoping it does.

WHY PCA FIRST IS NOT OPTIONAL
--------------------------------------------------------------------------
Inception and C3D vectors are typically 2048-4096 dimensions. DBSCAN relies
on a Euclidean neighbourhood radius (`eps`) meaning something -- in high
dimensions, distances between essentially all pairs of points concentrate
towards the same value (the well-known curse of dimensionality), so no
choice of eps separates dense regions from sparse ones. Reducing to
`feature_pca_components` dimensions via PCA, after StandardScaler, is what
makes density-based clustering meaningful here at all. This is reported
explicitly (explained variance retained) so the tradeoff is visible.

Usage:

    python -m pedsafe.detection.anomaly_clustering \\
        --data data/raw/UCF-Crime \\
        --features data/raw/features/inception --feature-type inception
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import ClusteringConfig, Config, load_config
from .dataset import scan_dataset
from .feature_loader import (
    build_feature_matrix,
    match_features_to_videos,
    scan_feature_root,
)


@dataclass
class ClusteringResult:
    feature_type: str
    n_videos: int
    n_pca_components: int
    explained_variance_ratio: float
    n_clusters: int
    n_noise: int
    cluster_label_purity: Dict[str, Dict[str, float]] = field(default_factory=dict)
    labels: List[int] = field(default_factory=list)
    video_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "feature_type": self.feature_type, "n_videos": self.n_videos,
            "n_pca_components": self.n_pca_components,
            "explained_variance_ratio": self.explained_variance_ratio,
            "n_clusters": self.n_clusters, "n_noise": self.n_noise,
            "noise_fraction": self.n_noise / self.n_videos if self.n_videos else 0.0,
            "cluster_label_purity": self.cluster_label_purity,
        }

    def print_report(self) -> None:
        print(f"--- feature-space DBSCAN: {self.feature_type} ---")
        print(f"  videos clustered        : {self.n_videos}")
        print(f"  PCA components          : {self.n_pca_components} "
              f"(explained variance retained: {self.explained_variance_ratio:.1%})")
        print(f"  clusters found          : {self.n_clusters}")
        print(f"  noise points (candidate anomalies): {self.n_noise} "
              f"({self.n_noise / max(self.n_videos, 1):.1%})")
        print()
        print("  cluster composition (label used ONLY for this report, "
              "not for clustering):")
        for cid, dist in sorted(self.cluster_label_purity.items(),
                                 key=lambda kv: kv[0]):
            total = sum(dist.values())
            top = max(dist.items(), key=lambda kv: kv[1])
            purity = top[1] / total if total else 0.0
            print(f"    cluster {cid:>4}: n={int(total):<4} "
                  f"dominant class = {top[0]:<14} purity = {purity:.1%}")


def cluster_feature_vectors(
    X: np.ndarray,
    cfg: ClusteringConfig,
) -> tuple:
    """StandardScaler -> PCA -> DBSCAN. Returns (labels, explained_variance_ratio, n_components_used)."""
    try:
        from sklearn.cluster import DBSCAN
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Feature-space DBSCAN requires scikit-learn: pip install scikit-learn"
        ) from exc

    if X.shape[0] == 0:
        return np.array([]), 0.0, 0

    scaled = StandardScaler().fit_transform(X)

    n_components = min(cfg.feature_pca_components, X.shape[0] - 1, X.shape[1])
    n_components = max(n_components, 1)
    pca = PCA(n_components=n_components, random_state=cfg.seed)
    reduced = pca.fit_transform(scaled)
    explained = float(pca.explained_variance_ratio_.sum())

    labels = DBSCAN(
        eps=cfg.feature_eps, min_samples=cfg.feature_min_samples
    ).fit_predict(reduced)

    return labels, explained, n_components


def run_feature_clustering(
    feature_type: str,
    feature_root: str,
    video_root: str,
    cfg: ClusteringConfig,
    min_frames: int = 16,
    frame_pooling: str = "mean",
    class_subset: Optional[Sequence[str]] = None,
) -> ClusteringResult:
    video_records = scan_dataset(video_root, class_subset=class_subset,
                                  min_frames=min_frames)
    feats = scan_feature_root(feature_root, feature_type, class_subset=class_subset)
    matched, match_report = match_features_to_videos(
        video_records, feats, frame_pooling=frame_pooling
    )
    match_report.print_report()
    if match_report.n_matched == 0:
        raise RuntimeError(
            f"No {feature_type} feature files matched any video. "
            "Run `python -m pedsafe.detection.feature_loader --verify` first."
        )

    X, classes, video_ids = build_feature_matrix(matched, frame_pooling)
    labels, explained, n_components = cluster_feature_vectors(X, cfg)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())

    purity: Dict[str, Dict[str, float]] = {}
    for lab in sorted(set(labels)):
        idxs = [i for i, l in enumerate(labels) if l == lab]
        counts = Counter(classes[i] for i in idxs)
        purity[str(lab)] = dict(counts)

    return ClusteringResult(
        feature_type=feature_type,
        n_videos=len(video_ids),
        n_pca_components=n_components,
        explained_variance_ratio=explained,
        n_clusters=n_clusters,
        n_noise=n_noise,
        cluster_label_purity=purity,
        labels=[int(l) for l in labels],
        video_ids=video_ids,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None, help="UCF-Crime video root")
    ap.add_argument("--features", required=True, help="feature root (Inception or C3D)")
    ap.add_argument("--feature-type", required=True, choices=["inception", "c3d"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--min-frames", type=int, default=16)
    ap.add_argument("--frame-pooling", default="mean", choices=["mean", "max"])
    ap.add_argument("--classes", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="optional path to write JSON report")
    args = ap.parse_args()

    full: Config = load_config(args.config)
    data_root = args.data or full.detection.dataset_root
    if not data_root:
        ap.error("no dataset root given: pass --data, or set detection.dataset_root")

    result = run_feature_clustering(
        args.feature_type, args.features, data_root, full.clustering,
        min_frames=args.min_frames, frame_pooling=args.frame_pooling,
        class_subset=args.classes,
    )
    result.print_report()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2))
        print(f"\nWrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
