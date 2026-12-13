"""
Coverage-bias and equity audit of camera-evidence routing (NOVELTY.md, C3).

QUESTION: where does a camera-evidence router send people AWAY from, and is
that pattern driven by where cameras happen to be rather than by risk?

AVOIDANCE BURDEN of area a, over a sample of OD pairs:
    S_a = sum_od metres of the SHORTEST route inside a
    R_a = sum_od metres of the CHOSEN route inside a
    diverted_a = sum_od max(0, S_od,a - R_od,a)
    burden_a   = diverted_a / S_a          share of a's through-traffic diverted
    net_a      = (R_a - S_a) / S_a         net gain/loss of foot traffic

REPORTED PER CONDITION
    Gini of diverted metres across areas (weighted by S_a);
    Spearman rho (bootstrap 95% CI over areas) of burden vs camera density
    (installed cameras per street-km) and vs each supplied area indicator;
    Wagstaff concentration index of burden ranked by each indicator;
    realised exposure, so equity is never reported without its safety cost.

CONDITIONS (the runner builds them)
    evidence_only        posterior field, unobserved = safe  (zero background)
    camera_presence      "more cameras = safer"
    unobserved_not_safe  posterior field, empirical background (proposed)
crossed with camera PLACEMENT: as deployed vs a spatially uniform
counterfactual with the same number of cameras on the same incidents.

WHAT THIS CAN AND CANNOT SHOW
    It shows how the METHOD behaves under a given layout. Correlations are not
    causal, and a simulated or assigned layout (e.g. Bengaluru's) says nothing
    about any real city. You can claim to have AUDITED bias, never to have
    removed it.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..network.graph import Camera, RoadNetwork


# ---------------------------------------------------------------------------
# Areas
# ---------------------------------------------------------------------------


def edge_areas_grid(network: RoadNetwork, cell_m: float) -> List[str]:
    """Area id of each edge = grid cell of its midpoint."""
    xmin, ymin, _, _ = network.bounds()
    out = []
    for e in network.edges:
        x, y = network.edge_midpoint(e)
        out.append(f"g{int((x - xmin) // cell_m)}_{int((y - ymin) // cell_m)}")
    return out


def edge_areas_from_nodes(network: RoadNetwork, node_area: Dict[str, str]) -> List[str]:
    """Area id of each edge from a node -> area mapping (e.g. census tract);
    uses the edge's first endpoint, falling back to the second."""
    out = []
    for e in network.edges:
        out.append(node_area.get(e.u) or node_area.get(e.v) or "unassigned")
    return out


# ---------------------------------------------------------------------------
# Camera layouts
# ---------------------------------------------------------------------------


def _cam(net: RoadNetwork, nid: str, i: int, prefix: str) -> Camera:
    n = net.nodes[nid]
    return Camera(id=f"{prefix}_{i:04d}", x=n.x, y=n.y, name=f"{prefix} camera at {nid}",
                  node_id=nid, lat=n.lat, lng=n.lng)


def place_cameras_clustered(network: RoadNetwork, n: int, seed: int = 0,
                            n_centres: int = 2, spread_m: float = 250.0,
                            prefix: str = "cl") -> List[Camera]:
    """Cameras concentrated around a few centres (a stylised 'commercial
    district' layout), for the smoke audit when no real layout is given."""
    rng = random.Random(seed)
    ids = sorted(network.nodes)
    centres = [network.nodes[rng.choice(ids)] for _ in range(n_centres)]
    w = []
    for nid in ids:
        nd = network.nodes[nid]
        d = min(math.hypot(nd.x - c.x, nd.y - c.y) for c in centres)
        w.append(math.exp(-0.5 * (d / spread_m) ** 2) + 1e-6)
    chosen: List[str] = []
    pool = list(zip(ids, w))
    for _ in range(min(n, len(ids))):
        tot = sum(x for _, x in pool)
        r = rng.random() * tot
        acc = 0.0
        for k, (nid, x) in enumerate(pool):
            acc += x
            if acc >= r:
                chosen.append(nid)
                pool.pop(k)
                break
    return [_cam(network, nid, i, prefix) for i, nid in enumerate(chosen)]


def place_cameras_uniform(network: RoadNetwork, n: int, seed: int = 0,
                          prefix: str = "un") -> List[Camera]:
    """Spatially stratified: one camera per cell of a ~sqrt(n) x sqrt(n) grid,
    at the node nearest the cell centre (ties broken by seed)."""
    rng = random.Random(seed)
    xmin, ymin, xmax, ymax = network.bounds()
    g = max(1, int(math.ceil(math.sqrt(n))))
    cells = [(i, j) for i in range(g) for j in range(g)]
    rng.shuffle(cells)
    dx, dy = (xmax - xmin) / g, (ymax - ymin) / g
    used: set = set()
    out: List[Camera] = []
    for i, j in cells[:n]:
        cx, cy = xmin + (i + 0.5) * dx, ymin + (j + 0.5) * dy
        best = min((nid for nid in network.nodes if nid not in used),
                   key=lambda nid: math.hypot(network.nodes[nid].x - cx,
                                              network.nodes[nid].y - cy))
        used.add(best)
        out.append(_cam(network, best, len(out), prefix))
    return out


# ---------------------------------------------------------------------------
# Burden and inequality measures
# ---------------------------------------------------------------------------


def avoidance_burden(network: RoadNetwork, pairs_routes: Sequence[Tuple[object, object]],
                     edge_area: Sequence[str], min_shortest_m: float = 1.0
                     ) -> Dict[str, Dict[str, float]]:
    """pairs_routes: [(shortest Route, chosen Route), ...]."""
    S: Dict[str, float] = {}
    R: Dict[str, float] = {}
    Dv: Dict[str, float] = {}
    L = [e.length_m for e in network.edges]
    for sp, ch in pairs_routes:
        s_a: Dict[str, float] = {}
        r_a: Dict[str, float] = {}
        for ei in sp.edge_indices:
            s_a[edge_area[ei]] = s_a.get(edge_area[ei], 0.0) + L[ei]
        for ei in ch.edge_indices:
            r_a[edge_area[ei]] = r_a.get(edge_area[ei], 0.0) + L[ei]
        for a in set(s_a) | set(r_a):
            sv, rv = s_a.get(a, 0.0), r_a.get(a, 0.0)
            S[a] = S.get(a, 0.0) + sv
            R[a] = R.get(a, 0.0) + rv
            Dv[a] = Dv.get(a, 0.0) + max(0.0, sv - rv)
    out: Dict[str, Dict[str, float]] = {}
    for a in S:
        if S[a] < min_shortest_m:
            continue
        out[a] = {"shortest_m": S[a], "chosen_m": R[a], "diverted_m": Dv[a],
                  "burden": Dv[a] / S[a], "net_change": (R[a] - S[a]) / S[a]}
    return out


def gini(values: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    """Weighted Gini coefficient (0 = equal, 1 = concentrated)."""
    x = np.asarray(values, float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    if not len(x) or w.sum() <= 0 or np.all(x == 0):
        return 0.0
    o = np.argsort(x)
    x, w = x[o], w[o]
    cw = np.cumsum(w)
    cxw = np.cumsum(x * w)
    # Area under the Lorenz curve by the trapezoid rule.
    Lx = np.concatenate([[0.0], cw / cw[-1]])
    Ly = np.concatenate([[0.0], cxw / cxw[-1]])
    B = np.sum((Lx[1:] - Lx[:-1]) * (Ly[1:] + Ly[:-1]) / 2.0)
    return float(1.0 - 2.0 * B)


def concentration_index(outcome: Sequence[float], rank_var: Sequence[float],
                        weights: Optional[Sequence[float]] = None) -> float:
    """Wagstaff/Kakwani concentration index, C = 2 cov_w(h, R) / mean_w(h),
    with R the weighted fractional rank of `rank_var`. C > 0: the outcome is
    concentrated among HIGH values of rank_var. (Standard health-economics
    definition; verify the variant your venue expects.)"""
    h = np.asarray(outcome, float)
    v = np.asarray(rank_var, float)
    w = np.ones_like(h) if weights is None else np.asarray(weights, float)
    if len(h) < 2 or w.sum() <= 0:
        return float("nan")
    o = np.argsort(v, kind="stable")
    h, w = h[o], w[o] / w.sum()
    R = np.cumsum(w) - w / 2.0
    mu = float(np.sum(w * h))
    if mu == 0:
        return 0.0
    cov = float(np.sum(w * (h - mu) * (R - np.sum(w * R))))
    return 2.0 * cov / mu


def spearman_ci(x: Sequence[float], y: Sequence[float], n_boot: int = 2000,
                seed: int = 0) -> Dict[str, float]:
    from scipy.stats import spearmanr

    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or np.all(x == x[0]) or np.all(y == y[0]):
        return {"rho": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan"), "n": int(len(x))}
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.all(x[i] == x[i][0]) or np.all(y[i] == y[i][0]):
            continue
        bs.append(spearmanr(x[i], y[i])[0])
    lo, hi = (np.quantile(bs, [0.025, 0.975]) if bs else (float("nan"), float("nan")))
    return {"rho": rho, "ci95_low": float(lo), "ci95_high": float(hi), "n": int(len(x))}


def camera_density(network: RoadNetwork, edge_area: Sequence[str],
                   camera_ids: Sequence[str]) -> Dict[str, float]:
    """Installed cameras per street-km in each area (camera -> area of its
    nearest edge midpoint)."""
    from scipy.spatial import cKDTree

    mid = np.array([network.edge_midpoint(e) for e in network.edges])
    tree = cKDTree(mid)
    km: Dict[str, float] = {}
    for e, a in zip(network.edges, edge_area):
        km[a] = km.get(a, 0.0) + e.length_m / 1000.0
    n: Dict[str, int] = {a: 0 for a in km}
    for cid in camera_ids:
        c = network.cameras[cid]
        _, j = tree.query([c.x, c.y])
        n[edge_area[int(j)]] = n.get(edge_area[int(j)], 0) + 1
    return {a: n[a] / km[a] if km[a] > 0 else 0.0 for a in km}


def summarise_condition(burden: Dict[str, Dict[str, float]], density: Dict[str, float],
                        indicators: Optional[Dict[str, Dict[str, float]]] = None,
                        realised_per_km: Optional[Sequence[float]] = None,
                        seed: int = 0) -> Dict[str, object]:
    areas = sorted(burden)
    b = [burden[a]["burden"] for a in areas]
    dv = [burden[a]["diverted_m"] for a in areas]
    S = [burden[a]["shortest_m"] for a in areas]
    dens = [density.get(a, 0.0) for a in areas]
    k = max(1, int(math.ceil(0.1 * len(areas))))
    top = sorted(dv, reverse=True)[:k]
    out: Dict[str, object] = {
        "n_areas": len(areas),
        "mean_burden": float(np.average(b, weights=S)) if areas else float("nan"),
        "max_burden": float(max(b)) if b else float("nan"),
        "gini_diverted": gini(dv, S),
        "top10pct_areas_share_of_diverted": float(sum(top) / sum(dv)) if sum(dv) > 0 else 0.0,
        "burden_vs_camera_density": spearman_ci(b, dens, seed=seed),
    }
    if indicators:
        names = sorted({k for v in indicators.values() for k in v})
        ind_out = {}
        for nm in names:
            sel = [i for i, a in enumerate(areas) if nm in indicators.get(a, {})]
            if len(sel) < 4:
                continue
            x = [indicators[areas[i]][nm] for i in sel]
            ind_out[nm] = {"spearman": spearman_ci([b[i] for i in sel], x, seed=seed),
                           "concentration_index": concentration_index(
                               [b[i] for i in sel], x, [S[i] for i in sel])}
        out["indicators"] = ind_out
    if realised_per_km is not None and len(realised_per_km):
        out["realised_per_km_mean"] = float(np.mean(realised_per_km))
    return out


def load_area_csv(path: str, key_col: str) -> Dict[str, Dict[str, float]]:
    """area_id -> {numeric column: value} from a CSV with header row."""
    import csv

    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            a = str(row[key_col])
            vals = {}
            for k, v in row.items():
                if k == key_col:
                    continue
                try:
                    vals[k] = float(v)
                except (TypeError, ValueError):
                    continue
            out[a] = vals
    return out
