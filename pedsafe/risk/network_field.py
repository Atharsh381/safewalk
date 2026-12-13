"""
A risk field that carries uncertainty and respects the walking network.

Gap-analysis items N2 (uncertainty that grows where observation is missing)
and N5 (network-distance propagation, reported as an ablation against the
legacy Euclidean Gaussian).

SCENARIOS, NOT PER-EDGE VARIANCES
---------------------------------
All edges near one camera are driven by the SAME uncertain camera risk. If
each edge carried an independent sigma, summing them along a route would
understate the route's variance. So we sample K joint scenarios:

    for s = 1..K:
        theta_c,s ~ Dirichlet(alpha_c)                  (per observed camera)
        r_c,s     = g(s . theta_c,s)                    (saturation, kappa)
        u_s       ~ Beta(a, b)                          (shared background)
        r_e,s     = 1 - (1 - b_e,s) * prod_c (1 - r_c,s * k(d(e, c)))

with b_e,s = u_s (background="uniform", the specified formula) or
b_e,s = (1 - cov_e) * u_s (background="coverage_weighted"). On an edge no
camera covers, both give r_e,s = u_s exactly.

k is a Gaussian of walking distance (distance="network") or straight-line
distance (distance="euclidean", the ablation), cut at influence_cutoff_m.
Edge mean / std are sample moments; the full (edges x K) matrix is kept so
route-level quantities (CVaR, intervals) are computed from joint draws.

UNOBSERVED MEANS UNKNOWN (Problem B)
------------------------------------
The background u_s replaces the constant unobserved_prior. Its default
Beta(0.8, 9.2) has mean 0.08 (the legacy value) but is wide (sd 0.082,
10-90% range 0.006-0.19), so an unobserved street reads as "uncertain", not
"a bit risky". With shared_unobserved=True ONE draw per scenario is shared by
every edge (the unknown is correlated: if the background is high, it is high
everywhere at once); False draws it per edge (ablation). Every edge carries
an `observed` flag (coverage >= observed_coverage_threshold, from cameras
WITH evidence) so callers never have to infer "unknown" from a mean of 0.08.

INCREMENTAL UPDATES (Problem A)
-------------------------------
* The camera->edge kernel depends only on geometry, so it is computed once
  per camera (KernelCache) and reused by every rebuild and update.
* Each camera draws its scenarios from its OWN random stream, seeded by
  (seed, camera id); the background has its own stream. Resampling camera C
  therefore cannot change any other camera's draws, and a field updated
  incrementally equals one built from scratch on the same posteriors.
* `with_camera_updates` recomputes only the edges inside the changed
  cameras' kernel footprints (<= influence_cutoff_m) and returns a NEW field
  (copy-on-write). A reader holding the old field keeps a consistent view;
  the old field is marked superseded and refuses further updates.
* kappa (the saturation constant) is held fixed by an update. Re-resolving
  it from one camera's change would rescale every edge in the city; it is
  re-resolved only on a full rebuild.

LIMITATION: Explanation helpers inherited from RiskField (risk_at,
dominant_camera_at, nearest_cameras) still use point-wise Euclidean
geometry. They are used only to NAME hotspots in text, never for routing.
"""

from __future__ import annotations

import copy
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import RiskConfig, UncertaintyConfig
from ..network.graph import RoadNetwork, bounded_dijkstra
from .posterior import (
    CameraPosterior,
    SensorModel,
    compute_camera_posteriors,
    posteriors_to_camera_risks,
    resolve_posterior_kappa,
)
from .scoring import Detection, RiskField

_SECONDS_PER_DAY = 86_400.0


class KernelCache:
    """camera id -> (edge indices, kernel weights), computed once per camera.

    The kernel is pure geometry (walking or straight-line distance from the
    camera to each edge, through a Gaussian, cut at the cutoff), so it never
    changes when evidence does. Computed lazily: a camera that never reports
    costs nothing.
    """

    def __init__(self, network: RoadNetwork, cfg: RiskConfig, distance: str):
        self.network = network
        self.sigma = float(cfg.influence_sigma_m)
        self.cutoff = float(cfg.influence_cutoff_m)
        self.distance = distance
        self._k: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._node_tree = None
        self._node_ids: Optional[List[str]] = None
        self._mid_tree = None
        self._mid: Optional[np.ndarray] = None

    def compatible(self, network: RoadNetwork, cfg: RiskConfig, distance: str) -> bool:
        return (network is self.network and distance == self.distance
                and float(cfg.influence_sigma_m) == self.sigma
                and float(cfg.influence_cutoff_m) == self.cutoff)

    def get(self, cid: str) -> Tuple[np.ndarray, np.ndarray]:
        hit = self._k.get(cid)
        if hit is None:
            hit = self._k[cid] = self._compute(cid)
        return hit

    def _gauss(self, d: np.ndarray) -> np.ndarray:
        return np.exp(-d * d / (2.0 * self.sigma * self.sigma))

    def _compute(self, cid: str) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.spatial import cKDTree

        net = self.network
        cam = net.cameras[cid]
        if self.distance == "euclidean":
            if self._mid_tree is None:
                self._mid = np.array([net.edge_midpoint(e) for e in net.edges])
                self._mid_tree = cKDTree(self._mid)
            idx = np.array(sorted(self._mid_tree.query_ball_point(
                [cam.x, cam.y], self.cutoff)), dtype=np.int64)
            if not len(idx):
                return np.zeros(0, np.int64), np.zeros(0)
            d = np.hypot(self._mid[idx, 0] - cam.x, self._mid[idx, 1] - cam.y)
            return idx, self._gauss(d)

        # Network distance: snap the camera to its node (or the nearest one),
        # walk outward to the cutoff, score each edge by its nearer endpoint
        # plus half its length (i.e. the distance to its midpoint).
        node = cam.node_id if cam.node_id in net.nodes else None
        if node is None:
            if self._node_tree is None:
                self._node_ids = list(net.nodes)
                self._node_tree = cKDTree(np.array(
                    [[net.nodes[n].x, net.nodes[n].y] for n in self._node_ids]))
            _, i = self._node_tree.query([cam.x, cam.y])
            node = self._node_ids[int(i)]
        off = float(np.hypot(net.nodes[node].x - cam.x, net.nodes[node].y - cam.y))
        dn = bounded_dijkstra(net, node, cutoff_m=self.cutoff, offset_m=off)
        best: Dict[int, float] = {}
        for n in dn:
            for _, ei in net.neighbours(n):
                if ei in best:
                    continue
                e = net.edges[ei]
                d = min(dn.get(e.u, np.inf), dn.get(e.v, np.inf)) + e.length_m / 2.0
                if d < self.cutoff:
                    best[ei] = d
        if not best:
            return np.zeros(0, np.int64), np.zeros(0)
        idx = np.array(sorted(best), dtype=np.int64)
        return idx, self._gauss(np.array([best[i] for i in idx]))


def _camera_rng(seed: int, cid: str) -> np.random.Generator:
    """An independent, reproducible stream per camera (see INCREMENTAL)."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF,
                                  zlib.crc32(cid.encode("utf-8"))])


def _background_rng(seed: int) -> np.random.Generator:
    # Three entropy words, so it can never coincide with a camera stream.
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, 0, 0xB6])


@dataclass
class NetworkRiskField(RiskField):
    """RiskField subclass: edge_risk() returns the scenario MEAN, so any
    code written for the legacy field (router, evaluation, UI) still works.
    New methods: edge_std, edge_cost_risk, edge_observed, edge_info,
    route_samples, route_risk_summary, with_camera_updates.
    """

    posteriors: Dict[str, CameraPosterior] = field(default_factory=dict)
    ucfg: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    kappa: float = 1.0
    #: Shared geometry cache; pass one in to skip recomputing kernels.
    kernel_cache: Optional[KernelCache] = field(default=None, repr=False)
    #: Time the posteriors' discount weights are valued at (unix s), if known.
    valuation_time: Optional[float] = None

    _scen: np.ndarray = field(default=None, repr=False)  # (E, K) float32
    _mean: np.ndarray = field(default=None, repr=False)
    _std: np.ndarray = field(default=None, repr=False)
    _coverage: np.ndarray = field(default=None, repr=False)
    _observed: np.ndarray = field(default=None, repr=False)  # bool (E,)
    _age: np.ndarray = field(default=None, repr=False)  # newest evidence age, days
    _u: np.ndarray = field(default=None, repr=False)  # (K,) or (E, K)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.kernel_cache is None or not self.kernel_cache.compatible(
                self.network, self.cfg, self.ucfg.distance):
            self.kernel_cache = KernelCache(self.network, self.cfg, self.ucfg.distance)
        self._superseded = False
        self._build()

    # -- construction ------------------------------------------------------

    def _observed_camera(self, cid: str) -> bool:
        p = self.posteriors.get(cid)
        return p is not None and p.is_observed and cid in self.network.cameras

    def _sample_camera(self, cid: str) -> np.ndarray:
        """r_c,s for s = 1..K from this camera's own stream."""
        K = int(self.ucfg.n_scenarios)
        x = self.posteriors[cid].sample_rates(_camera_rng(self.ucfg.seed, cid), K)
        return 1.0 - np.exp(-x / self.kappa)

    def _attach(self, cid: str) -> None:
        idx, w = self.kernel_cache.get(cid)
        for e, k in zip(idx.tolist(), w.tolist()):
            self._edge_cams[e][cid] = k

    def _detach(self, cid: str) -> None:
        idx, _ = self.kernel_cache.get(cid)
        for e in idx.tolist():
            self._edge_cams[e].pop(cid, None)

    def _build(self) -> None:
        E = len(self.network.edges)
        K = int(self.ucfg.n_scenarios)
        rng = _background_rng(self.ucfg.seed)
        a, b = self.ucfg.unobserved_beta_a, self.ucfg.unobserved_beta_b
        self._u = (rng.beta(a, b, size=K) if self.ucfg.shared_unobserved
                   else rng.beta(a, b, size=(E, K)))
        # Update-only state, shared along one chain of snapshots.
        self._edge_cams: List[Dict[str, float]] = [dict() for _ in range(E)]
        self._R: Dict[str, np.ndarray] = {}
        for cid in self.posteriors:
            if self._observed_camera(cid):
                self._attach(cid)
                self._R[cid] = self._sample_camera(cid)
        self._scen = np.empty((E, K), dtype=np.float32)
        self._mean = np.empty(E)
        self._std = np.empty(E)
        self._coverage = np.empty(E)
        self._observed = np.empty(E, dtype=bool)
        self._age = np.empty(E)
        self._recompute(np.arange(E))

    def _recompute(self, edges: np.ndarray, step: int = 25) -> None:
        """Rewrite every per-edge output for `edges` from the current
        camera scenarios. Exact (not a delta): no drift across updates."""
        edges = np.asarray(edges, dtype=np.int64)
        n = len(edges)
        if n == 0:
            return
        K = int(self.ucfg.n_scenarios)
        thr = self.ucfg.observed_coverage_threshold
        rows: List[int] = []
        cams: List[str] = []
        wts: List[float] = []
        for local, e in enumerate(edges.tolist()):
            for cid, k in self._edge_cams[e].items():
                rows.append(local)
                cams.append(cid)
                wts.append(k)

        log_surv = np.zeros((n, K))
        cov_log = np.zeros(n)
        age = np.full(n, np.inf)
        age_any = np.full(n, np.inf)
        if rows:
            from scipy.sparse import csr_matrix

            r = np.asarray(rows, dtype=np.int64)
            w = np.asarray(wts)
            order = sorted(set(cams))
            slot = {c: i for i, c in enumerate(order)}
            ci = np.array([slot[c] for c in cams], dtype=np.int64)
            Rm = np.stack([self._R[c] for c in order])
            nnz = len(w)
            M = csr_matrix((np.ones(nnz), (r, np.arange(nnz))), shape=(n, nnz))
            for s0 in range(0, K, step):
                blk = Rm[ci, s0:s0 + step] * w[:, None]
                log_surv[:, s0:s0 + step] = M @ np.log1p(-np.clip(blk, 0, 1 - 1e-12))
            np.add.at(cov_log, r, np.log1p(-np.clip(w, 0, 1 - 1e-12)))
            ages = np.array([
                self.posteriors[c].newest_age_days
                if self.posteriors[c].newest_age_days is not None else np.inf
                for c in order
            ])[ci]
            strong = w >= thr
            np.minimum.at(age, r[strong], ages[strong])
            np.minimum.at(age_any, r, ages)

        cov = 1.0 - np.exp(cov_log)
        observed = cov >= thr
        # An edge observed only through several weak cameras still has an
        # evidence age: fall back to its newest covering camera.
        age = np.where(observed & ~np.isfinite(age), age_any, age)
        age[~observed] = np.inf

        u = self._u if self._u.ndim == 1 else self._u[edges]
        u = np.broadcast_to(u, (n, K))
        if self.ucfg.background == "coverage_weighted":
            u = (1.0 - cov)[:, None] * u
        scen = 1.0 - (1.0 - u) * np.exp(log_surv)

        self._scen[edges] = scen.astype(np.float32)
        self._mean[edges] = scen.mean(axis=1)
        self._std[edges] = scen.std(axis=1, ddof=1) if K > 1 else 0.0
        self._coverage[edges] = cov
        self._observed[edges] = observed
        self._age[edges] = age

    def _refresh_active(self) -> None:
        self._active = []
        for cam_id, cr in self.camera_risks.items():
            cam = self.network.cameras.get(cam_id)
            if cam is not None and cr.risk > 1e-9:
                self._active.append((cam, cr.risk))

    # -- incremental update (Problem A) --------------------------------------

    def footprint(self, cid: str) -> np.ndarray:
        """Edge indices within the camera's kernel cutoff."""
        if cid not in self.network.cameras:
            return np.zeros(0, np.int64)
        return self.kernel_cache.get(cid)[0]

    def with_camera_updates(
        self,
        posteriors: Dict[str, CameraPosterior],
        valuation_time: Optional[float] = None,
    ) -> Tuple["NetworkRiskField", Dict[str, float]]:
        """A new field with these cameras' posteriors replaced.

        Only edges inside the changed cameras' footprints are recomputed;
        every other edge is carried over bit-for-bit. kappa is unchanged.
        Returns (new_field, stats). This field is left intact for readers
        and marked superseded.
        """
        if self._superseded:
            raise RuntimeError(
                "this NetworkRiskField was superseded by a newer update; "
                "apply updates to the latest snapshot")
        t0 = time.perf_counter()
        new = copy.copy(self)
        for name in ("_scen", "_mean", "_std", "_coverage", "_observed", "_age"):
            setattr(new, name, getattr(self, name).copy())
        new.posteriors = dict(self.posteriors)
        new.camera_risks = dict(self.camera_risks)
        new._edge_cache = {}
        self._superseded = True
        new._superseded = False

        touched: Set[int] = set()
        for cid, post in posteriors.items():
            was = cid in new._R
            new.posteriors[cid] = post
            new.camera_risks[cid] = posteriors_to_camera_risks({cid: post}, new.kappa)[cid]
            now_obs = new._observed_camera(cid)
            if now_obs or was:
                touched.update(new.footprint(cid).tolist())
            if now_obs:
                if not was:
                    new._attach(cid)
                new._R[cid] = new._sample_camera(cid)
            elif was:
                new._detach(cid)
                del new._R[cid]
        edges = np.array(sorted(touched), dtype=np.int64)
        new._recompute(edges)
        new._refresh_active()
        if valuation_time is not None:
            new.valuation_time = float(valuation_time)
        return new, {
            "cameras_updated": float(len(posteriors)),
            "edges_updated": float(len(edges)),
            "update_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # -- per-edge queries ----------------------------------------------------

    def edge_risk(self, edge_index: int) -> float:  # overrides RiskField
        return float(self._mean[edge_index])

    def edge_std(self, edge_index: int) -> float:
        return float(self._std[edge_index])

    def edge_cost_risk(self, edge_index: int, kappa_sigma: float) -> float:
        """mu + kappa * sigma, the risk term of the risk-averse cost (N4)."""
        return float(self._mean[edge_index] + kappa_sigma * self._std[edge_index])

    def edge_coverage(self, edge_index: int) -> float:
        return float(self._coverage[edge_index])

    def edge_observed(self, edge_index: int) -> bool:
        """True iff cameras WITH evidence cover this edge (cov >= threshold)."""
        return bool(self._observed[edge_index])

    def edge_evidence_age(self, edge_index: int,
                          now: Optional[float] = None) -> Optional[float]:
        """Days since the newest evidence covering this edge; None when the
        edge is unobserved. With `now`, measured at `now` instead of at the
        field's valuation time."""
        a = self._age[edge_index]
        if not np.isfinite(a):
            return None
        if now is not None and self.valuation_time is not None:
            a = a + max(0.0, now - self.valuation_time) / _SECONDS_PER_DAY
        return float(a)

    def edge_info(self, edge_index: int, now: Optional[float] = None) -> Dict[str, object]:
        return {
            "observed": self.edge_observed(edge_index),
            "mu": self.edge_risk(edge_index),
            "sigma": self.edge_std(edge_index),
            "coverage": self.edge_coverage(edge_index),
            "evidence_age_days": self.edge_evidence_age(edge_index, now),
        }

    def background_interval(self, lo: float = 0.10, hi: float = 0.90) -> Tuple[float, float]:
        """Exact [lo, hi] quantiles of the background Beta(a, b)."""
        from scipy.stats import beta

        q = beta(self.ucfg.unobserved_beta_a, self.ucfg.unobserved_beta_b).ppf([lo, hi])
        return float(q[0]), float(q[1])

    @property
    def n_scenarios(self) -> int:
        return int(self._scen.shape[1])

    # -- route-level (N4, N7) ------------------------------------------------

    def route_samples(self, edge_indices: Sequence[int],
                      lengths: Sequence[float]) -> np.ndarray:
        """Route exposure X_s = sum_e L_e r_e,s for every scenario s."""
        if not len(edge_indices):
            return np.zeros(self.n_scenarios)
        L = np.asarray(lengths, dtype=np.float64)
        return L @ self._scen[np.asarray(edge_indices, int)].astype(np.float64)

    def unobserved_stretches(self, route, min_length_m: float = 0.0) -> List[Dict[str, float]]:
        """Contiguous unobserved runs along a route, with each run's
        per-metre risk interval taken from the same joint scenarios."""
        idx = list(route.edge_indices)
        L = list(route.edge_lengths)
        out: List[Dict[str, float]] = []
        pos = 0.0
        i = 0
        while i < len(idx):
            if self._observed[idx[i]]:
                pos += L[i]
                i += 1
                continue
            j = i
            while j + 1 < len(idx) and not self._observed[idx[j + 1]]:
                j += 1
            seg_len = float(sum(L[i:j + 1]))
            if seg_len >= min_length_m and seg_len > 0:
                X = self.route_samples(idx[i:j + 1], L[i:j + 1]) / seg_len
                out.append({
                    "start_index": i, "end_index": j,
                    "start_m": pos, "end_m": pos + seg_len, "length_m": seg_len,
                    "q10": float(np.quantile(X, 0.10)),
                    "q90": float(np.quantile(X, 0.90)),
                })
            pos += seg_len
            i = j + 1
        return out

    def route_risk_summary(self, route, beta: Optional[float] = None) -> Dict[str, float]:
        beta = self.ucfg.cvar_beta if beta is None else beta
        X = self.route_samples(route.edge_indices, route.edge_lengths)
        idx = np.asarray(route.edge_indices, int)
        L = np.asarray(route.edge_lengths, float)
        # What an independence assumption would claim, for comparison.
        indep_sd = float(np.sqrt(np.sum((L * self._std[idx]) ** 2))) if len(idx) else 0.0
        ages = [a for a in self._age[idx] if np.isfinite(a)] if len(idx) else []
        cov = self._coverage[idx] if len(idx) else np.zeros(0)
        obs = self._observed[idx] if len(idx) else np.zeros(0, bool)
        tot = L.sum() if len(L) else 0.0
        unobs_m = float(L[~obs].sum()) if len(L) else 0.0
        bg_lo, bg_hi = self.background_interval()
        return {
            "mean": float(X.mean()),
            "std": float(X.std(ddof=1)) if len(X) > 1 else 0.0,
            "std_if_independent": indep_sd,
            "cvar": cvar(X, beta),
            "cvar_beta": beta,
            "q10": float(np.quantile(X, 0.10)),
            "q90": float(np.quantile(X, 0.90)),
            "newest_evidence_age_days": float(min(ages)) if ages else None,
            "oldest_evidence_age_days": float(max(ages)) if ages else None,
            "weakly_observed_fraction": (
                float(L[cov < 0.10].sum() / tot) if tot > 0 else 0.0
            ),
            "unobserved_fraction": unobs_m / tot if tot > 0 else 0.0,
            "unobserved_metres": unobs_m,
            "unobserved_stretches": self.unobserved_stretches(route),
            "background_q10": bg_lo,
            "background_q90": bg_hi,
            "valuation_time": self.valuation_time,
        }

    def stats(self) -> Dict[str, float]:
        base = super().stats()
        L = np.array([e.length_m for e in self.network.edges])
        base.update({
            "mean_edge_std": float(self._std.mean()) if len(self._std) else 0.0,
            "n_scenarios": float(self.n_scenarios),
            "distance": self.ucfg.distance,
            "background": self.ucfg.background,
            "kappa": self.kappa,
            "n_observed_edges": float(self._observed.sum()),
            "observed_length_share": (
                float(L[self._observed].sum() / L.sum()) if L.sum() > 0 else 0.0
            ),
        })
        return base


def cvar(samples: np.ndarray, beta: float) -> float:
    """Mean of the worst (1 - beta) share of samples (upper tail)."""
    x = np.sort(np.asarray(samples, dtype=np.float64))
    if not len(x):
        return 0.0
    k = max(1, int(np.ceil((1.0 - beta) * len(x))))
    return float(x[-k:].mean())


def field_from_posteriors(
    network: RoadNetwork,
    posteriors: Dict[str, CameraPosterior],
    rcfg: Optional[RiskConfig] = None,
    ucfg: Optional[UncertaintyConfig] = None,
    kappa: Optional[float] = None,
    kernel_cache: Optional[KernelCache] = None,
    valuation_time: Optional[float] = None,
) -> NetworkRiskField:
    """Posteriors -> scenario field. kappa=None re-resolves it from the
    observed cameras (the batch rule); pass a value to hold it fixed."""
    rcfg = rcfg or RiskConfig()
    ucfg = ucfg or UncertaintyConfig()
    if kappa is None:
        kappa = resolve_posterior_kappa(posteriors, rcfg)
    return NetworkRiskField(
        network=network,
        camera_risks=posteriors_to_camera_risks(posteriors, kappa),
        cfg=rcfg, posteriors=posteriors, ucfg=ucfg, kappa=kappa,
        kernel_cache=kernel_cache, valuation_time=valuation_time,
    )


def build_network_risk_field(
    network: RoadNetwork,
    detections: Sequence[Detection],
    sensor: SensorModel,
    rcfg: Optional[RiskConfig] = None,
    ucfg: Optional[UncertaintyConfig] = None,
    now: Optional[float] = None,
    kernel_cache: Optional[KernelCache] = None,
) -> NetworkRiskField:
    """Detections -> posteriors -> scenario field, in one call."""
    rcfg = rcfg or RiskConfig()
    ucfg = ucfg or UncertaintyConfig()
    post = compute_camera_posteriors(
        detections, sensor, ucfg=ucfg, rcfg=rcfg, now=now,
        known_cameras=network.cameras.keys(),
    )
    return field_from_posteriors(network, post, rcfg, ucfg,
                                 kernel_cache=kernel_cache, valuation_time=now)
