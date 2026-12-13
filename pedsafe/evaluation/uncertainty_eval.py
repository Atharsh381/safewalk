"""
Evaluation for the research-gap extensions (H1-H4, N7).

All ground truth here is REAL held-out incidents from a later time period
(see geo.benchmark). Nothing is scored against the simulator that produced
the evidence, which is what made the legacy risk evaluation circular.

  H1  camera_window_calibration  Brier / ECE of per-window crime probability
  H2  (reuse risk_eval AUC / PAI with the network vs Euclidean field)
  H3  realised_exposure + paired_test  worst-decile exposure at equal detour
  N7  interval_coverage  do predicted route intervals cover realised exposure?
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..detection.calibration import binary_ece
from ..geo.benchmark import project_latlng
from ..geo.crime_data import CrimeIncident
from ..network.graph import RoadNetwork
from ..taxonomy import severity_of


# ---------------------------------------------------------------------------
# H1: camera-level calibration
# ---------------------------------------------------------------------------


def camera_window_labels(
    network: RoadNetwork,
    camera_ids: Sequence[str],
    incidents: Sequence[CrimeIncident],
    t0: float, t1: float, window_hours: float, radius_m: float,
) -> Dict[str, np.ndarray]:
    """camera -> 0/1 per test window: did a real incident occur nearby?"""
    win = window_hours * 3600.0
    n = int(math.ceil((t1 - t0) / win))
    out = {c: np.zeros(n) for c in camera_ids}
    xy = {c: (network.cameras[c].x, network.cameras[c].y) for c in camera_ids}
    for inc in incidents:
        if not (t0 <= inc.timestamp < t1):
            continue
        x, y = project_latlng(network, inc.lat, inc.lng)
        w = int((inc.timestamp - t0) // win)
        for c, (cx, cy) in xy.items():
            if math.hypot(cx - x, cy - y) <= radius_m:
                out[c][w] = 1.0
    return out


def camera_window_calibration(
    predicted: Dict[str, float], labels: Dict[str, np.ndarray], n_bins: int = 10
) -> Dict[str, float]:
    """Brier and ECE of a per-window probability against realised windows.

    `predicted[c]` is the model's probability that a window at camera c
    contains an incident (e.g. CameraPosterior.p_crime for the proposed
    model; a raw confidence-weighted crime rate for the baseline).
    """
    p, y = [], []
    for c, lab in labels.items():
        if c not in predicted:
            continue
        p.extend([predicted[c]] * len(lab))
        y.extend(lab.tolist())
    p_a, y_a = np.clip(np.array(p), 0, 1), np.array(y)
    if not len(p_a):
        return {"brier": float("nan"), "ece": float("nan"), "n": 0}
    # Discrimination as well as calibration: a CONSTANT predictor equal to the
    # base rate can score a good Brier/ECE while carrying no camera-specific
    # information. AUC (0.5 for a constant) exposes that.
    pos, neg = p_a[y_a == 1], p_a[y_a == 0]
    auc = float("nan")
    if len(pos) and len(neg):
        from scipy.stats import rankdata
        r = rankdata(np.concatenate([pos, neg]))
        auc = float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                    / (len(pos) * len(neg)))
    return {"brier": float(np.mean((p_a - y_a) ** 2)),
            "ece": binary_ece(p_a, y_a, n_bins), "auc": auc, "n": int(len(p_a)),
            "base_rate": float(y_a.mean()),
            "pred_spread_sd": float(np.std(list(predicted[c] for c in labels
                                                if c in predicted)))}


def raw_confidence_rate(detections) -> Dict[str, float]:
    """Baseline for H1: mean softmax confidence of crime calls per clip."""
    num: Dict[str, float] = {}
    den: Dict[str, float] = {}
    for d in detections:
        reps = max(1, int(d.count))
        den[d.camera_id] = den.get(d.camera_id, 0.0) + reps
        if d.is_crime:
            num[d.camera_id] = num.get(d.camera_id, 0.0) + d.confidence * reps
    return {c: num.get(c, 0.0) / v for c, v in den.items() if v > 0}


# ---------------------------------------------------------------------------
# H3: realised exposure on later real incidents
# ---------------------------------------------------------------------------


def _point_segment_dist(px, py, ax, ay, bx, by) -> np.ndarray:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.zeros_like(px) if L2 == 0 else np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def realised_exposure(
    network: RoadNetwork, route, incidents: Sequence[CrimeIncident],
    buffer_m: float = 50.0, per_km: bool = True,
) -> float:
    """Severity-weighted count of real incidents within `buffer_m` of the
    route, each counted once (optionally per km walked)."""
    if not incidents or not route.edge_indices:
        return 0.0
    pts = np.array([project_latlng(network, i.lat, i.lng) for i in incidents])
    w = np.array([severity_of(i.mapped_class) * max(1, i.count) for i in incidents])
    near = np.zeros(len(incidents), bool)
    for ei in route.edge_indices:
        e = network.edges[ei]
        a, b = network.nodes[e.u], network.nodes[e.v]
        near |= _point_segment_dist(pts[:, 0], pts[:, 1], a.x, a.y, b.x, b.y) <= buffer_m
    total = float(w[near].sum())
    if per_km:
        km = route.length_m / 1000.0
        return total / km if km > 0 else 0.0
    return total


# ---------------------------------------------------------------------------
# N7: route-level interval coverage
# ---------------------------------------------------------------------------


def fit_exposure_scale(pred_mean: Sequence[float], realised: Sequence[float]) -> float:
    """Least-squares scale (through the origin) from risk-metres to realised
    incident units, fitted on a SEPARATE calibration set of OD pairs/period.

    Needed because predicted exposure (risk-metres, a relative index) and
    realised exposure (incidents) are in different units; coverage is
    meaningless without putting them on one scale first.
    """
    x, y = np.asarray(pred_mean, float), np.asarray(realised, float)
    d = float(x @ x)
    return float(x @ y) / d if d > 0 else 0.0


def interval_coverage(
    lo: Sequence[float], hi: Sequence[float], realised: Sequence[float],
    scale: float = 1.0,
) -> Dict[str, float]:
    lo_a = np.asarray(lo, float) * scale
    hi_a = np.asarray(hi, float) * scale
    r = np.asarray(realised, float)
    inside = (r >= lo_a) & (r <= hi_a)
    return {"coverage": float(inside.mean()) if len(r) else float("nan"),
            "mean_width": float(np.mean(hi_a - lo_a)) if len(r) else float("nan"),
            "n": int(len(r))}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def worst_decile_mean(values: Sequence[float]) -> float:
    v = np.sort(np.asarray(values, float))
    if not len(v):
        return float("nan")
    k = max(1, int(math.ceil(0.1 * len(v))))
    return float(v[-k:].mean())


def bootstrap_ci(diffs: Sequence[float], n_boot: int = 5000, seed: int = 0,
                 level: float = 0.95) -> Tuple[float, float]:
    d = np.asarray(diffs, float)
    if not len(d):
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    a = (1 - level) / 2
    return (float(np.quantile(means, a)), float(np.quantile(means, 1 - a)))


def paired_test(baseline: Sequence[float], proposed: Sequence[float]) -> Dict[str, float]:
    """Wilcoxon signed-rank on per-OD-pair differences + bootstrap CI."""
    from scipy.stats import wilcoxon

    b, p = np.asarray(baseline, float), np.asarray(proposed, float)
    d = p - b
    out = {"n": int(len(d)), "mean_diff": float(d.mean()) if len(d) else float("nan"),
           "median_diff": float(np.median(d)) if len(d) else float("nan")}
    lo, hi = bootstrap_ci(d)
    out.update({"ci95_low": lo, "ci95_high": hi})
    if len(d) and np.any(d != 0):
        res = wilcoxon(p, b, zero_method="wilcox")
        out["wilcoxon_stat"] = float(res.statistic)
        out["p_value"] = float(res.pvalue)
    else:
        out["wilcoxon_stat"], out["p_value"] = float("nan"), 1.0
    # Rank-biserial effect size (matched pairs).
    nz = d[d != 0]
    if len(nz):
        from scipy.stats import rankdata
        r = rankdata(np.abs(nz))
        out["rank_biserial"] = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
    return out


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda t: t[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
