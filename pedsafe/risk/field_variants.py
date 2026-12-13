"""
Controlled variants of a NetworkRiskField, for the decision-level ablation
(NOVELTY.md, contribution C1) and the audits that reuse it (C3, C4).

Every function here returns a NEW, read-only field. The input field is never
modified, so one posterior build can be reused across many ablation cells.

  rebackground(field, mode)   how unobserved streets are valued
      "wide"      the shared Beta background (the proposed "unobserved != safe")
      "constant"  the Beta mean on every scenario: a point value, no spread
      "zero"      unobserved streets carry no risk ("unobserved = safe")

  decorrelate(field, seed)    uncertainty structure
      Each edge's K scenario values are permuted independently. Per-edge mean
      and std are unchanged, so the router's mu + kappa*sigma cost and every
      route found by Dijkstra are identical. Only route-level quantities built
      from JOINT draws (route std, CVaR, q10/q90) change. This isolates the
      effect of assuming independent per-edge uncertainty.

  CameraPresenceField          the "more cameras = safer" baseline
      risk(e) = 1 - coverage of e by INSTALLED cameras, regardless of what the
      cameras recorded. This mirrors the assumption behind camera-seeking
      routers such as OSRM-CCTV (Sintonen et al., arXiv 2108.09369, as
      described in the prior-work survey; that paper's exact cost function was
      not re-checked here, so describe this as "in the spirit of", not as a
      reimplementation).

  retemper_detections(dets, from_T, to_T)
      Re-express each detection's probability vector at another softmax
      temperature. If p = softmax(z / from_T) then
      softmax(log p * from_T / to_T) = softmax(z / to_T) exactly, so raw and
      temperature-scaled evidence can both be produced from one clip bank.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import RiskConfig
from ..network.graph import RoadNetwork
from .network_field import KernelCache, NetworkRiskField
from .scoring import Detection

BACKGROUND_MODES = ("wide", "constant", "zero", "empirical")


def _detached_copy(field: NetworkRiskField) -> NetworkRiskField:
    new = copy.copy(field)
    for name in ("_scen", "_mean", "_std", "_coverage", "_observed", "_age"):
        setattr(new, name, getattr(field, name).copy())
    new._edge_cache = {}
    # A derived view: it must never be used as the base of a live update,
    # because it shares the update-only state (_edge_cams, _R) with `field`.
    new._superseded = True
    return new


def empirical_background_beta(field: NetworkRiskField,
                              min_var: float = 1e-4) -> tuple:
    """Method-of-moments Beta(a, b) fitted to OBSERVED cameras' risks.

    Camera risk r_c = g(mu_c) is a RELATIVE index (kappa is auto-calibrated so
    the 85th-percentile camera scores ~0.63), while the default background
    Beta(0.8, 9.2) is an ABSOLUTE 0.08. Mixing the two makes every watched
    street look several times riskier than an unwatched one, whatever the
    camera recorded. Fitting the background to the observed cameras puts it
    on the same scale: an unwatched street is valued like a random watched
    one, with the city-wide spread as its uncertainty.

    ASSUMPTION (state it): unwatched streets are exchangeable with watched
    ones. If cameras were sited at expected hotspots this OVER-states the
    risk of unwatched streets; if sited at landmarks/commercial areas the
    direction is unknown.
    """
    obs = [cid for cid, cr in field.camera_risks.items()
           if field.posteriors.get(cid) is not None and field.posteriors[cid].is_observed]
    r = np.array([field.camera_risks[c].risk for c in obs], dtype=np.float64)
    if len(r) < 2:
        return field.ucfg.unobserved_beta_a, field.ucfg.unobserved_beta_b
    # PREDICTIVE moments of a random watched camera's risk (law of total
    # variance): between-camera spread of the means PLUS the mean
    # within-camera posterior variance. Using the between-camera spread alone
    # makes "unknown" look MORE certain than "watched with weak evidence"
    # (seen on the smoke benchmark: route SD rose as cameras were added).
    within = [float(np.var(field._R[c])) for c in obs
              if getattr(field, "_R", None) is not None and c in field._R]
    m = float(np.clip(r.mean(), 1e-4, 1 - 1e-4))
    v = float(max(r.var(ddof=1) + (np.mean(within) if within else 0.0), min_var))
    v = min(v, m * (1 - m) * 0.999)
    k = m * (1 - m) / v - 1.0
    return m * k, (1 - m) * k


def rebackground(field: NetworkRiskField, mode: str,
                 beta: Optional[tuple] = None) -> NetworkRiskField:
    """Same camera evidence, different treatment of unobserved streets.

    For mode="empirical", `beta=(a, b)` fixes the background instead of
    re-fitting it from this field's observed cameras. Use it whenever fields
    with DIFFERENT camera sets are compared (VoI curves, outage draws), or
    the prior moves with the evidence and confounds the comparison.
    """
    if mode not in BACKGROUND_MODES:
        raise ValueError(f"mode must be one of {BACKGROUND_MODES}")
    if mode == "wide":
        return field
    a, b = field.ucfg.unobserved_beta_a, field.ucfg.unobserved_beta_b
    K = field.n_scenarios
    if mode == "empirical":
        a_new, b_new = beta if beta is not None else empirical_background_beta(field)
        rng = np.random.default_rng(field.ucfg.seed + 7919)
        u = rng.beta(a_new, b_new, size=K)
        new = _detached_copy(field)
        new._u = u if field._u.ndim == 1 else rng.beta(a_new, b_new, size=field._u.shape)
        # Evidence must REPLACE the background where it exists; adding a
        # city-typical background on top of camera risk would double count.
        new.ucfg = dataclasses.replace(field.ucfg, unobserved_beta_a=a_new,
                                       unobserved_beta_b=b_new,
                                       background="coverage_weighted")
        new._recompute(np.arange(len(field.network.edges)))
        return new
    if mode == "zero":
        u = np.zeros(K)
        # Display-only parameters so background_interval() reports ~[0, 0].
        a_new, b_new = 1e-9, 1.0
    else:  # constant
        m = a / (a + b)
        u = np.full(K, m)
        a_new, b_new = m * 1e8, (1.0 - m) * 1e8
    new = _detached_copy(field)
    new._u = u if field._u.ndim == 1 else np.broadcast_to(u, field._u.shape).copy()
    new.ucfg = dataclasses.replace(field.ucfg, unobserved_beta_a=a_new,
                                   unobserved_beta_b=b_new)
    new._recompute(np.arange(len(field.network.edges)))
    return new


def decorrelate(field: NetworkRiskField, seed: int = 0) -> NetworkRiskField:
    """Independent per-edge uncertainty with the SAME per-edge marginals."""
    rng = np.random.default_rng(seed)
    new = _detached_copy(field)
    scen = new._scen
    E, K = scen.shape
    # Row-wise independent permutations, vectorised.
    order = np.argsort(rng.random((E, K)), axis=1)
    new._scen = np.take_along_axis(scen, order, axis=1)
    return new


class CameraPresenceField:
    """'More cameras = safer': risk falls with installed-camera coverage.

    Implements only what the router and the evaluation need (edge_risk,
    edge_observed, n_scenarios-free). It has no sigma, so it can only be used
    with expected-risk routing, which is how such systems route.
    """

    def __init__(self, network: RoadNetwork, rcfg: Optional[RiskConfig] = None,
                 distance: str = "network",
                 kernel_cache: Optional[KernelCache] = None,
                 camera_ids: Optional[Sequence[str]] = None):
        rcfg = rcfg or RiskConfig()
        self.network = network
        kc = kernel_cache if (kernel_cache is not None and
                              kernel_cache.compatible(network, rcfg, distance)) \
            else KernelCache(network, rcfg, distance)
        cams = list(camera_ids) if camera_ids is not None else list(network.cameras)
        log_unc = np.zeros(len(network.edges))
        for cid in cams:
            if cid not in network.cameras:
                continue
            idx, w = kc.get(cid)
            np.add.at(log_unc, idx, np.log1p(-np.clip(w, 0.0, 1.0 - 1e-12)))
        self.coverage = 1.0 - np.exp(log_unc)
        self._risk = 1.0 - self.coverage
        self.camera_ids = cams

    def edge_risk(self, edge_index: int) -> float:
        return float(self._risk[edge_index])

    def edge_observed(self, edge_index: int) -> bool:
        return bool(self.coverage[edge_index] >= 0.10)

    def all_edge_risks(self) -> List[float]:
        return self._risk.tolist()


def retemper_probs(probs: Dict[str, float], from_T: float, to_T: float) -> Dict[str, float]:
    if from_T <= 0 or to_T <= 0:
        raise ValueError("temperatures must be positive")
    if abs(from_T - to_T) < 1e-12:
        return dict(probs)
    names = list(probs)
    z = np.log(np.clip(np.array([probs[n] for n in names], dtype=np.float64),
                       1e-300, 1.0)) * (from_T / to_T)
    z = np.exp(z - z.max())
    z /= z.sum()
    return {n: float(v) for n, v in zip(names, z)}


def retemper_detections(dets: Sequence[Detection], from_T: float,
                        to_T: float) -> List[Detection]:
    """Copies of `dets` with probability vectors moved from from_T to to_T.

    The recorded crime_type/confidence are recomputed from the new vector by
    argmax, so legacy consumers see the same evidence as posterior ones.
    """
    out: List[Detection] = []
    for d in dets:
        nd = copy.copy(d)
        if d.probs:
            nd.probs = retemper_probs(d.probs, from_T, to_T)
            pred = max(nd.probs, key=nd.probs.get)
            nd.crime_type, nd.confidence = pred, nd.probs[pred]
        out.append(nd)
    return out
