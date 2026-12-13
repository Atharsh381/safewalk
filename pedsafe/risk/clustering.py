"""
DBSCAN spatial clustering -- a SECOND, comparable risk-mapping method.

--------------------------------------------------------------------------
THIS DOES NOT REPLACE THE GAUSSIAN-KERNEL RISK FIELD
--------------------------------------------------------------------------
`risk/scoring.py::RiskField` (Gaussian-kernel spreading + noisy-OR
combination) remains the system default and the ONLY risk field the router,
frontend, and demo scripts use unless you explicitly ask for this one.
`DBSCANRiskField` below implements the exact same query interface
(`risk_at`, `edge_risk`, `stats`, `hotspots`) so it is a drop-in-comparable
ALTERNATIVE, built specifically so the two can be evaluated side by side
(see `compare_risk_fields` and evaluation/risk_eval.py) -- not so one quietly
replaces the other.

WHAT DBSCAN ADDS THAT A GAUSSIAN KERNEL DOES NOT
--------------------------------------------------------------------------
The Gaussian approach treats every camera as its own independent bump of
risk that decays smoothly with distance -- two cameras 30m apart and two
cameras 300m apart both just "add up" via noisy-OR, with no notion that the
first pair forms one dense, connected danger zone while the second pair are
two separate incidents that happen to be nearby.

DBSCAN groups cameras into density-connected CLUSTERS first, using a
neighbourhood radius `spatial_eps_m`. This changes the reported picture in a
specific way: a genuine cluster of 4 risky cameras within `spatial_eps_m` of
each other is now reported and reasoned about as ONE hotspot region (worth
naming/avoiding as a whole), while a single isolated risky camera with no
risky neighbours becomes a DBSCAN "noise" point -- which is NOT discarded
here (dropping it would silently make the map more dangerous than it is
reported to be); it is instead treated as a cluster of one, exactly as
before.

WHY A SEPARATE eps FROM THE GAUSSIAN SIGMA
--------------------------------------------------------------------------
`influence_sigma_m` (Gaussian) answers "how far does one camera's risk
bleed". `spatial_eps_m` (DBSCAN) answers "how close must two cameras be to
count as the same hotspot". These are different questions and are
deliberately configured independently in ClusteringConfig.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import ClusteringConfig, RiskConfig
from ..network.graph import Camera, RoadNetwork
from .scoring import CameraRisk, Detection, _clamp01, compute_camera_risks


@dataclass
class HotspotCluster:
    """One DBSCAN cluster of risky cameras (or a singleton noise point)."""

    cluster_id: int  # -1 reserved internally for "not yet assigned"; noise
                      # points are given their OWN positive singleton ids here
    camera_ids: List[str]
    centroid_x: float
    centroid_y: float
    risk: float  # aggregate risk, per ClusteringConfig.cluster_risk_reduction
    is_singleton: bool  # True if this was a DBSCAN noise point


def _aggregate(values: List[float], method: str) -> float:
    if not values:
        return 0.0
    if method == "max":
        return max(values)
    if method == "mean":
        return sum(values) / len(values)
    raise ValueError(f"Unknown cluster_risk_reduction '{method}'")


def cluster_camera_risks(
    network: RoadNetwork,
    camera_risks: Dict[str, CameraRisk],
    cfg: ClusteringConfig,
    min_risk: float = 1e-9,
) -> List[HotspotCluster]:
    """Group risky cameras into DBSCAN hotspot clusters.

    Cameras with risk <= min_risk are excluded entirely (same convention as
    RiskField's `_active` list) -- clustering "no risk" points would be
    meaningless. Requires scikit-learn.
    """
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Spatial DBSCAN clustering requires scikit-learn: "
            "pip install scikit-learn"
        ) from exc

    active: List[Tuple[str, Camera, float]] = []
    for cam_id, cr in camera_risks.items():
        if cr.risk <= min_risk:
            continue
        cam = network.cameras.get(cam_id)
        if cam is None:
            continue
        active.append((cam_id, cam, cr.risk))

    if not active:
        return []

    coords = np.array([[cam.x, cam.y] for _, cam, _ in active])
    labels = DBSCAN(
        eps=cfg.spatial_eps_m, min_samples=cfg.spatial_min_samples
    ).fit_predict(coords)

    clusters: Dict[int, List[int]] = {}
    next_singleton_id = int(labels.max()) + 1 if len(labels) else 0
    for i, lab in enumerate(labels):
        if lab == -1:
            # Noise point: NOT discarded. Becomes its own singleton cluster
            # so it still contributes risk downstream, unchanged from how
            # an isolated risky camera behaves in the Gaussian model.
            clusters[next_singleton_id] = [i]
            next_singleton_id += 1
        else:
            clusters.setdefault(int(lab), []).append(i)

    out: List[HotspotCluster] = []
    for cid, idxs in clusters.items():
        cam_ids = [active[i][0] for i in idxs]
        xs = [active[i][1].x for i in idxs]
        ys = [active[i][1].y for i in idxs]
        risks = [active[i][2] for i in idxs]
        out.append(HotspotCluster(
            cluster_id=cid,
            camera_ids=cam_ids,
            centroid_x=sum(xs) / len(xs),
            centroid_y=sum(ys) / len(ys),
            risk=_aggregate(risks, cfg.cluster_risk_reduction),
            is_singleton=len(idxs) == 1,
        ))
    return out


@dataclass
class DBSCANRiskField:
    """Same query surface as RiskField, backed by hotspot clusters instead
    of per-camera Gaussian spreading.

    Distance falloff from a cluster still uses a Gaussian kernel with
    `risk.influence_sigma_m` (reusing RiskConfig's spatial-decay parameter is
    intentional: the point of this comparison is to isolate the effect of
    CLUSTERING vs. not clustering, not to also change the falloff shape).
    """

    network: RoadNetwork
    clusters: List[HotspotCluster]
    risk_cfg: RiskConfig = field(default_factory=RiskConfig)
    _edge_cache: Dict[int, float] = field(default_factory=dict, repr=False)

    def _kernel(self, dist_m: float) -> float:
        if dist_m >= self.risk_cfg.influence_cutoff_m:
            return 0.0
        s = self.risk_cfg.influence_sigma_m
        return math.exp(-(dist_m * dist_m) / (2.0 * s * s))

    def risk_at(self, x: float, y: float) -> float:
        prior = self.risk_cfg.unobserved_prior
        survive = 1.0 - prior
        for c in self.clusters:
            k = self._kernel(math.hypot(c.centroid_x - x, c.centroid_y - y))
            if k <= 0.0:
                continue
            survive *= 1.0 - c.risk * k
        return _clamp01(1.0 - survive)

    def edge_risk(self, edge_index: int) -> float:
        cached = self._edge_cache.get(edge_index)
        if cached is not None:
            return cached
        edge = self.network.edges[edge_index]
        a = self.network.nodes[edge.u]
        b = self.network.nodes[edge.v]
        r_u = self.risk_at(a.x, a.y)
        r_v = self.risk_at(b.x, b.y)
        r_m = self.risk_at((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)
        value = _clamp01((r_u + 4.0 * r_m + r_v) / 6.0)
        self._edge_cache[edge_index] = value
        return value

    def all_edge_risks(self) -> List[float]:
        return [self.edge_risk(i) for i in range(len(self.network.edges))]

    def stats(self) -> Dict[str, float]:
        risks = self.all_edge_risks()
        if not risks:
            return {}
        risks_sorted = sorted(risks)
        n = len(risks_sorted)

        def pct(p: float) -> float:
            return risks_sorted[min(n - 1, int(p * n))]

        return {
            "n_edges": float(n),
            "mean_edge_risk": sum(risks) / n,
            "median_edge_risk": pct(0.50),
            "p90_edge_risk": pct(0.90),
            "max_edge_risk": risks_sorted[-1],
            "min_edge_risk": risks_sorted[0],
            "frac_edges_above_0.5": sum(1 for r in risks if r > 0.5) / n,
            "n_clusters": float(len(self.clusters)),
            "n_singleton_clusters": float(sum(1 for c in self.clusters if c.is_singleton)),
        }

    def hotspots(self, k: int = 5) -> List[HotspotCluster]:
        return sorted(self.clusters, key=lambda c: -c.risk)[:k]


def build_dbscan_risk_field(
    network: RoadNetwork,
    detections,
    risk_cfg: Optional[RiskConfig] = None,
    clustering_cfg: Optional[ClusteringConfig] = None,
    now: Optional[float] = None,
) -> DBSCANRiskField:
    """detections -> a ready-to-query DBSCAN-based risk field.

    Uses the SAME evidence-weighting (decay, severity, saturation) as
    build_risk_field() via compute_camera_risks -- only the spatial-spreading
    step differs. This isolates clustering as the one variable being
    compared.
    """
    risk_cfg = risk_cfg or RiskConfig()
    clustering_cfg = clustering_cfg or ClusteringConfig()
    camera_risks = compute_camera_risks(
        detections, cfg=risk_cfg, now=now, known_cameras=network.cameras.keys()
    )
    clusters = cluster_camera_risks(network, camera_risks, clustering_cfg)
    return DBSCANRiskField(network=network, clusters=clusters, risk_cfg=risk_cfg)


# ---------------------------------------------------------------------------
# Comparing the two methods
# ---------------------------------------------------------------------------


def compare_risk_fields(gaussian_field, dbscan_field) -> Dict[str, float]:
    """Edge-level comparison of the Gaussian and DBSCAN risk fields.

    Both fields must be built over the SAME RoadNetwork (edge indices must
    line up) for this comparison to be meaningful.
    """
    g_risks = np.array(gaussian_field.all_edge_risks())
    d_risks = np.array(dbscan_field.all_edge_risks())
    if len(g_risks) != len(d_risks):
        raise ValueError(
            "Risk fields were built over different networks "
            f"({len(g_risks)} vs {len(d_risks)} edges) -- cannot compare edge-by-edge."
        )

    diff = g_risks - d_risks
    corr = (
        float(np.corrcoef(g_risks, d_risks)[0, 1])
        if g_risks.std() > 1e-9 and d_risks.std() > 1e-9 else float("nan")
    )
    return {
        "n_edges": len(g_risks),
        "pearson_correlation": corr,
        "mean_abs_difference": float(np.mean(np.abs(diff))),
        "max_abs_difference": float(np.max(np.abs(diff))) if len(diff) else 0.0,
        "gaussian_mean_risk": float(g_risks.mean()),
        "dbscan_mean_risk": float(d_risks.mean()),
        "gaussian_frac_above_0.5": float((g_risks > 0.5).mean()),
        "dbscan_frac_above_0.5": float((d_risks > 0.5).mean()),
    }
