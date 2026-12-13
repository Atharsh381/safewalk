"""
Soft-event network Hawkes process (NOVELTY.md, contribution C2).

PROBLEM
-------
A video classifier produces a stream of fired detections at cameras. Some are
real crimes, some are false positives (Normal clips the classifier got
wrong). Fitting a self-exciting model to this stream as if every detection
were real inflates the background rate and corrupts the triggering estimate.

MODEL
-----
The fired-detection stream is the superposition of two point processes on
the set of cameras c = 1..C (time in days):

  real events  (network Hawkes, periodic background, walking-distance kernel)
      lambda_H(c, t) = mu_c * p(h(t))
                     + sum_{j real, t_j < t} kappa * omega e^{-omega (t - t_j)} * K_sigma(c, c_j)
      K_sigma(c, c') = exp(-d(c, c')^2 / 2 sigma^2) / sum_c'' exp(-d(c'', c')^2 / 2 sigma^2)
      d = walking distance on the street graph; p(h) = hour-of-day profile,
      time-average 1. Columns of K sum to 1, so kappa is the branching ratio.

  false detections (clutter: homogeneous Poisson per camera)
      lambda_F(c, t) = nu_c

Each detection i also carries a MARK x_i (the clip). The classifier reports
p_i = P(crime | x_i), calibrated on a validation set whose crime share is rho.
By Bayes' rule the classifier's odds factor into a likelihood ratio and the
validation prior odds:

    p_i / (1 - p_i) = [f_R(x_i) / f_F(x_i)] * [rho / (1 - rho)]

Only FIRED clips enter the stream, so the mark densities are conditional on
firing: f_R(x | fired) = f_R(x) / recall and f_F(x | fired) = f_F(x) / FAR.
The mark likelihood ratio used in the E-step is therefore

    LR_i = [p_i / (1 - p_i)] / [rho / (1 - rho)] * FAR / recall.

Using p_i itself as the prior probability that i is real would count the
base rate twice: the intensities lambda_H and nu already model how often real
and false detections occur. Dividing out rho (and correcting for firing) is
what makes the classifier enter as evidence about the MARK, not as a second
opinion about the rate. (This derivation is ours; check it before relying on
it, and state the calibration assumption it needs.)

E-STEP (mean-field)
-------------------
    r_i      = lambda_H,i LR_i / (lambda_H,i LR_i + nu_{c_i})      P(i real)
    P_bg,i   = r_i mu_{c_i} p(h_i) / lambda_H,i                    i is a background event
    P_ij     = r_i r_j kappa g(t_i - t_j) K(c_i, c_j) / lambda_H,i  j triggered i
where lambda_H,i uses the current r_j to weight potential parents. Exact EM
would need the joint posterior over which earlier detections are real; the
mean-field substitution (expected parent weights) is an APPROXIMATION and is
named as such in the paper. The log-likelihood is therefore not guaranteed to
increase monotonically; convergence is judged on parameter change.

M-STEP (closed form except sigma)
---------------------------------
    mu_c, p(h)  separable Poisson margins of P_bg (exact MLE for mu_c p(h))
    kappa       sum P_ij / sum_j r_j (1 - e^{-omega (T - t_j)})
    omega       sum P_ij / sum P_ij (t_i - t_j)     (boundary term ignored)
    sigma       1-D bounded search on sum P_ij log K_sigma(c_i, c_j)
    nu_c        sum_{i at c} (1 - r_i) / T

FIT MODES (same detections, different use of the confidence)
------------------------------------------------------------
    "hard"           every fired detection is real (r_i = 1). Standard practice.
    "weighted"       r_i = p_i, fixed: a confidence-weighted likelihood. Has no
                     generative justification; included because it is the
                     obvious shortcut a reviewer will ask about.
    "mixture_flat"   learned r_i with LR_i = 1 and a clutter process: the
                     detector's score is ignored. In the spirit of UNHaP
                     (Loison, Staerman & Moreau, AISTATS 2025), NOT a
                     reimplementation of it (UNHaP is temporal-only and uses
                     its own noise model).
    "mixture_prior"  learned r_i with the classifier LR_i. Proposed.

KNOWN LIMITATIONS (state them)
------------------------------
* Missed detections (false negatives) are not modelled: a thinned Hawkes
  process is not a Hawkes process. The simulator includes them so their bias
  is MEASURED; compare against the "oracle labels" fit (hard mode on exactly
  the detected real events) to separate the false-positive problem, which this
  model targets, from the missed-event problem, which ETAS detection-
  probability methods target.
* Events are located at cameras, not on continuous street positions.
* The LR assumes p_i is calibrated for crime-vs-Normal at validation prior rho
  and that the crime-type mix at deployment does not change f_R.
* nu_c and mu_c are only weakly identified when LR_i = 1 (the mixture_flat
  mode): both are rates at the same camera. The classifier marks are what
  separate them; measure, do not assume, how well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..network.graph import Camera, RoadNetwork, bounded_dijkstra
from ..taxonomy import NORMAL_CLASS

FIT_MODES = ("hard", "weighted", "mixture_flat", "mixture_prior")
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class EventStream:
    """Detections on [0, T) days, sorted by time."""

    t: np.ndarray            # (N,) days since stream origin
    cam: np.ndarray          # (N,) int camera index
    p: np.ndarray            # (N,) calibrated P(crime | clip); 1.0 for exact events
    T: float                 # observation window length, days
    camera_ids: List[str]
    real: Optional[np.ndarray] = None  # (N,) bool, ground truth (simulation only)

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float64)
        self.cam = np.asarray(self.cam, dtype=np.int64)
        self.p = np.asarray(self.p, dtype=np.float64)
        if self.real is not None:
            self.real = np.asarray(self.real, dtype=bool)
        if len(self.t) and np.any(np.diff(self.t) < 0):
            o = np.argsort(self.t, kind="stable")
            self.t, self.cam, self.p = self.t[o], self.cam[o], self.p[o]
            if self.real is not None:
                self.real = self.real[o]
        if len(self.t) and (self.t.min() < 0 or self.t.max() >= self.T):
            raise ValueError("event times must lie in [0, T)")

    @property
    def n(self) -> int:
        return int(len(self.t))

    @property
    def n_cameras(self) -> int:
        return len(self.camera_ids)

    def subset(self, mask: np.ndarray) -> "EventStream":
        return EventStream(self.t[mask], self.cam[mask], self.p[mask], self.T,
                           self.camera_ids,
                           None if self.real is None else self.real[mask])

    def window(self, t0: float, t1: float) -> "EventStream":
        """Events in [t0, t1), re-timed to start at 0."""
        m = (self.t >= t0) & (self.t < t1)
        return EventStream(self.t[m] - t0, self.cam[m], self.p[m], t1 - t0,
                           self.camera_ids,
                           None if self.real is None else self.real[m])


@dataclass
class HawkesParams:
    mu: np.ndarray            # (C,) background rate, events/day
    hour_profile: np.ndarray  # (24,) time-average 1
    kappa: float              # branching ratio
    omega: float              # temporal decay, 1/day
    sigma_m: float            # spatial kernel scale, walking metres
    nu: Optional[np.ndarray] = None  # (C,) clutter rate, detections/day

    def copy(self) -> "HawkesParams":
        return replace(self, mu=self.mu.copy(), hour_profile=self.hour_profile.copy(),
                       nu=None if self.nu is None else self.nu.copy())

    def to_dict(self) -> dict:
        return {"mu_total_per_day": float(self.mu.sum()),
                "kappa": float(self.kappa), "omega_per_day": float(self.omega),
                "sigma_m": float(self.sigma_m),
                "nu_total_per_day": None if self.nu is None else float(self.nu.sum()),
                "hour_profile": self.hour_profile.tolist()}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def camera_distance_matrix(network: RoadNetwork, camera_ids: Sequence[str],
                           cutoff_m: float = 2000.0) -> np.ndarray:
    """Walking distance between cameras (m); inf beyond `cutoff_m`.

    d(a, b) = gap(a -> its node) + network distance + gap(its node <- b).
    """
    cams: List[Camera] = [network.cameras[c] for c in camera_ids]
    nodes, gaps = [], []
    for cam in cams:
        nid = cam.node_id if cam.node_id in network.nodes else network.nearest_node(cam.x, cam.y)
        n = network.nodes[nid]
        nodes.append(nid)
        gaps.append(math.hypot(cam.x - n.x, cam.y - n.y))
    C = len(cams)
    D = np.full((C, C), np.inf)
    by_node: Dict[str, List[int]] = {}
    for i, nid in enumerate(nodes):
        by_node.setdefault(nid, []).append(i)
    for i in range(C):
        dist = bounded_dijkstra(network, nodes[i], cutoff_m, gaps[i])
        for nid, d in dist.items():
            for j in by_node.get(nid, ()):
                dd = d + gaps[j]
                if dd <= cutoff_m:
                    D[i, j] = min(D[i, j], dd)
    np.fill_diagonal(D, 0.0)
    return np.minimum(D, D.T)


def spatial_kernel(D: np.ndarray, sigma_m: float) -> np.ndarray:
    """K[dest, src]; every column sums to 1."""
    W = np.where(np.isfinite(D), np.exp(-0.5 * (np.where(np.isfinite(D), D, 0.0)
                                                 / sigma_m) ** 2), 0.0)
    return W / np.maximum(W.sum(axis=0, keepdims=True), _EPS)


def _hour_index(t_days: np.ndarray) -> np.ndarray:
    return (np.floor(np.mod(t_days, 1.0) * 24.0).astype(np.int64)) % 24


def _hour_exposure(t0: float, t1: float) -> np.ndarray:
    """Days spent in each hour-of-day bin over [t0, t1)."""
    out = np.zeros(24)
    if t1 <= t0:
        return out
    full = math.floor(t1 - t0)
    out += full / 24.0
    a = t0 + full
    while a < t1 - 1e-12:
        hb = math.floor(a * 24.0 + 1e-9)       # absolute hour index
        end = min(t1, (hb + 1) / 24.0)
        out[int(hb) % 24] += end - a
        a = end
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_network_hawkes(params: HawkesParams, D: np.ndarray, T: float,
                            rng: np.random.Generator,
                            max_events: int = 500_000) -> EventStream:
    """Exact simulation by the cluster (branching) representation.

    Returns the TRUE events (p = 1, real = True). Requires kappa < 1.
    """
    if not 0 <= params.kappa < 1:
        raise ValueError("kappa must be in [0, 1) for a stable process")
    C = len(params.mu)
    K = spatial_kernel(D, params.sigma_m)
    prof = params.hour_profile / params.hour_profile.mean()
    hp = prof / prof.sum()
    days = max(1, int(math.floor(T)))
    ts: List[float] = []
    cs: List[int] = []
    for c in range(C):
        n = rng.poisson(params.mu[c] * T)
        if n:
            d = rng.integers(0, days, size=n)
            h = rng.choice(24, size=n, p=hp)
            t = d + (h + rng.random(n)) / 24.0
            t = t[t < T]
            ts.extend(t.tolist())
            cs.extend([c] * len(t))
    queue = list(range(len(ts)))
    while queue:
        if len(ts) > max_events:
            raise RuntimeError("simulation exceeded max_events; lower kappa or mu")
        nxt: List[int] = []
        for j in queue:
            k = rng.poisson(params.kappa)
            if not k:
                continue
            dt = rng.exponential(1.0 / params.omega, size=k)
            dest = rng.choice(C, size=k, p=K[:, cs[j]])
            for a, b in zip(dt, dest):
                tc = ts[j] + a
                if tc < T:
                    ts.append(tc)
                    cs.append(int(b))
                    nxt.append(len(ts) - 1)
        queue = nxt
    t_arr = np.asarray(ts)
    c_arr = np.asarray(cs, dtype=np.int64)
    return EventStream(t_arr, c_arr, np.ones(len(t_arr)), T,
                       [str(i) for i in range(C)], np.ones(len(t_arr), bool))


# ---------------------------------------------------------------------------
# Detector: observation model (simulation) and mark model (fitting)
# ---------------------------------------------------------------------------


def _fit_platt(p: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Logistic regression of y on logit(p): returns (a, b). Tiny L2 on b-1
    and a keeps it finite when the fired set is nearly separable."""
    from scipy.optimize import minimize

    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

    def nll(w: np.ndarray) -> float:
        s = w[0] + w[1] * z
        return float(np.sum(np.logaddexp(0.0, s) - y * s)
                     + 1e-3 * (w[0] ** 2 + (w[1] - 1.0) ** 2))

    res = minimize(nll, np.array([0.0, 1.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _fires(probs: Dict[str, float], threshold: float) -> bool:
    pred = max(probs, key=probs.get)
    return pred != NORMAL_CLASS and probs[pred] >= threshold


def _p_crime(probs: Dict[str, float]) -> float:
    return float(1.0 - probs.get(NORMAL_CLASS, 0.0))


@dataclass
class DetectorSim:
    """How a held-out clip bank turns true events and Normal footage into
    fired detections. Same firing rule as detection.infer.detection_from_probs
    (argmax not Normal and max probability >= threshold)."""

    crime_fired_p: np.ndarray
    normal_fired_p: np.ndarray
    recall: float
    far: float

    @classmethod
    def from_clip_bank(cls, bank, threshold: float = 0.5) -> "DetectorSim":
        crime_p, crime_n, norm_p, norm_n = [], 0, [], 0
        for cls_name, rows in bank.entries.items():
            for _, probs in rows:
                fired = _fires(probs, threshold)
                if cls_name == NORMAL_CLASS:
                    norm_n += 1
                    if fired:
                        norm_p.append(_p_crime(probs))
                else:
                    crime_n += 1
                    if fired:
                        crime_p.append(_p_crime(probs))
        if not crime_n or not norm_n:
            raise ValueError("clip bank needs both crime and Normal clips")
        if not crime_p:
            raise ValueError("no crime clip fires at this threshold")
        return cls(np.asarray(crime_p), np.asarray(norm_p),
                   len(crime_p) / crime_n, len(norm_p) / norm_n)

    def observe(self, truth: EventStream, clips_per_day: float,
                rng: np.random.Generator) -> EventStream:
        """Thin the true events by recall, draw their marks, add clutter."""
        keep = rng.random(truth.n) < self.recall
        t_r = truth.t[keep]
        c_r = truth.cam[keep]
        p_r = rng.choice(self.crime_fired_p, size=len(t_r)) if len(t_r) else np.zeros(0)
        rate = self.far * clips_per_day
        ts, cs = [t_r], [c_r]
        ps = [p_r]
        if rate > 0 and len(self.normal_fired_p):
            for c in range(truth.n_cameras):
                n = rng.poisson(rate * truth.T)
                if n:
                    ts.append(rng.random(n) * truth.T)
                    cs.append(np.full(n, c, np.int64))
                    ps.append(rng.choice(self.normal_fired_p, size=n))
        t = np.concatenate(ts)
        real = np.concatenate([np.ones(len(t_r), bool),
                               np.zeros(len(t) - len(t_r), bool)])
        return EventStream(t, np.concatenate(cs), np.concatenate(ps), truth.T,
                           truth.camera_ids, real)


@dataclass
class MarkModel:
    """Validation-set quantities that turn p_i into a mark likelihood ratio.

    log-odds P(real | p, fired) on validation = platt_a + platt_b * logit(p)

    With platt_a = 0, platt_b = 1 this assumes p is already calibrated for
    crime-vs-Normal AMONG FIRED clips, and LR reduces to
    [p/(1-p)] / [rho/(1-rho)] * FAR/recall. That assumption FAILS in
    practice: multiclass temperature scaling does not calibrate the derived
    binary score on the fired subset (on the smoke classifier, fired clips
    with p = 0.85 are crimes only ~49% of the time). Fit the Platt map on
    fired validation clips (from_probs does this by default) so that
    E[LR | false, fired] ~= 1, which a valid likelihood ratio must satisfy.
    """

    rho: float      # crime share of the calibration (validation) set
    recall: float   # P(fire | crime clip) on validation
    far: float      # P(fire | Normal clip) on validation
    platt_a: float = 0.0
    platt_b: float = 1.0
    platt_fitted: bool = False

    def __post_init__(self) -> None:
        for name in ("rho", "recall", "far"):
            v = getattr(self, name)
            if not 0.0 < v < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {v}")

    @property
    def fired_prior_odds(self) -> float:
        """Odds that a FIRED validation clip is a crime."""
        return (self.rho / (1.0 - self.rho)) * (self.recall / self.far)

    def likelihood_ratio(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        z = np.log(p / (1.0 - p))
        log_post_odds = np.clip(self.platt_a + self.platt_b * z, -50.0, 50.0)
        return np.exp(log_post_odds) / self.fired_prior_odds

    def to_dict(self) -> dict:
        return {"rho": self.rho, "recall": self.recall, "far": self.far,
                "platt_a": self.platt_a, "platt_b": self.platt_b,
                "platt_fitted": self.platt_fitted}

    @classmethod
    def from_probs(cls, probs: np.ndarray, labels: np.ndarray,
                   class_names: Sequence[str], threshold: float = 0.5,
                   fit_platt: bool = True) -> "MarkModel":
        """From validation probability vectors and labels (NOT test)."""
        names = list(class_names)
        ni = names.index(NORMAL_CLASS)
        labels = np.asarray(labels)
        pred = probs.argmax(axis=1)
        fired = (pred != ni) & (probs.max(axis=1) >= threshold)
        crime = labels != ni
        m = cls(rho=float(crime.mean()), recall=float(fired[crime].mean()),
                far=float(max(fired[~crime].mean(), 1e-6)))
        if fit_platt:
            p = 1.0 - probs[fired, ni]
            y = crime[fired].astype(float)
            if 0 < y.sum() < len(y):
                m.platt_a, m.platt_b = _fit_platt(p, y)
                m.platt_fitted = True
        return m

    @classmethod
    def from_calibration(cls, art) -> "MarkModel":
        """APPROXIMATE, from a CalibrationArtifact's validation confusion
        counts: assumes the argmax rule and ignores the confidence threshold.
        Prefer from_probs when validation probabilities are available."""
        names = list(art.class_names)
        ni = names.index(NORMAL_CLASS)
        counts = np.asarray(art.confusion_counts, dtype=np.float64)
        row = counts.sum(axis=1)
        crime_rows = [i for i in range(len(names)) if i != ni]
        n_crime = row[crime_rows].sum()
        recall = (n_crime - counts[crime_rows, ni].sum()) / max(n_crime, _EPS)
        far = (row[ni] - counts[ni, ni]) / max(row[ni], _EPS)
        rho = n_crime / max(row.sum(), _EPS)
        return cls(rho=float(rho), recall=float(np.clip(recall, 1e-6, 1 - 1e-6)),
                   far=float(np.clip(far, 1e-6, 1 - 1e-6)))


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


@dataclass
class HawkesFit:
    mode: str
    params: HawkesParams
    r: np.ndarray                  # P(event i is real)
    loglik_trace: List[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False

    def to_dict(self) -> dict:
        return {"mode": self.mode, "params": self.params.to_dict(),
                "n_iter": self.n_iter, "converged": self.converged,
                "final_loglik": self.loglik_trace[-1] if self.loglik_trace else None,
                "mean_r": float(self.r.mean()) if len(self.r) else None}


def _pairs(stream: EventStream, D: np.ndarray, max_lag: float) -> Tuple[np.ndarray, ...]:
    t, cam = stream.t, stream.cam
    N = len(t)
    if N < 2:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0)
    lo = np.searchsorted(t, t - max_lag, side="left")
    counts = np.arange(N) - lo
    counts = np.maximum(counts, 0)
    total = int(counts.sum())
    if total == 0:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0)
    ii = np.repeat(np.arange(N), counts)
    starts = np.repeat(lo, counts)
    offs = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    jj = starts + offs
    dt = t[ii] - t[jj]
    ok = (dt > 0) & np.isfinite(D[cam[ii], cam[jj]])
    return ii[ok], jj[ok], dt[ok]


def fit_soft_hawkes(
    stream: EventStream,
    D: np.ndarray,
    mode: str = "mixture_prior",
    mark: Optional[MarkModel] = None,
    max_iter: int = 300,
    tol: float = 1e-5,
    max_lag_days: float = 7.0,
    init: Optional[HawkesParams] = None,
    fit_sigma: bool = True,
    sigma_bounds: Tuple[float, float] = (20.0, 3000.0),
    shrink_days: float = 3.0,
    profile_pseudo: float = 0.05,
) -> HawkesFit:
    """EM for the four fit modes described in the module docstring.

    Shrinkage (applied identically in every mode, so comparisons are fair):
    mu_c and nu_c are Gamma-Poisson posterior means that pull each camera
    toward the city-average rate with the weight of `shrink_days` days of
    observation; the hour profile receives `profile_pseudo` of a flat profile.
    Without it, a camera whose detections are all explained as clutter gets
    mu_c -> 0 and any later real event there has log-intensity -> -inf. With
    it the EM is penalised (MAP), not maximum likelihood: say so.
    Measured on the virtual grid (6 seeds): with shrink_days = 0, 9 of 12
    mixture fits collapsed; any value >= 1 prevented it; clean-data kappa
    bias grew from -0.019 (0 days) to -0.026 (3 days) to -0.033 (7 days).
    Report a sensitivity sweep over this value.
    """
    if mode not in FIT_MODES:
        raise ValueError(f"mode must be one of {FIT_MODES}")
    if mode == "mixture_prior" and mark is None:
        raise ValueError("mixture_prior needs a MarkModel")
    C, N, T = stream.n_cameras, stream.n, stream.T
    if D.shape != (C, C):
        raise ValueError("D must be (n_cameras, n_cameras)")
    cam, t = stream.cam, stream.t
    hour = _hour_index(t)
    hexp = _hour_exposure(0.0, T)
    mixture = mode.startswith("mixture")

    if init is None:
        counts = np.bincount(cam, minlength=C).astype(float)
        par = HawkesParams(mu=np.maximum(counts / (2 * T), 1e-6), hour_profile=np.ones(24),
                           kappa=0.3, omega=1.0, sigma_m=300.0,
                           nu=np.maximum(counts / (2 * T), 1e-6) if mixture else None)
    else:
        par = init.copy()
        if mixture and par.nu is None:
            par.nu = np.maximum(np.bincount(cam, minlength=C) / (2 * T), 1e-6)
    if mode == "hard":
        r = np.ones(N)
    elif mode == "weighted":
        r = np.clip(stream.p, 0.0, 1.0).copy()
    else:
        r = np.full(N, 0.5)
    LR = (mark.likelihood_ratio(stream.p) if mode == "mixture_prior"
          else np.ones(N))

    ii, jj, dt = _pairs(stream, D, max_lag_days)
    trace: List[float] = []
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        prof = par.hour_profile
        K = spatial_kernel(D, par.sigma_m)
        kp = K[cam[ii], cam[jj]]
        g = par.omega * np.exp(-par.omega * dt)
        trig_pair = r[jj] * par.kappa * g * kp
        trig = np.bincount(ii, trig_pair, minlength=N)
        bg = par.mu[cam] * prof[hour]
        lamH = np.maximum(bg + trig, _EPS)
        if mixture:
            num = lamH * LR
            r_new = num / (num + par.nu[cam])
        else:
            r_new = r
        P_bg = r_new * bg / lamH
        P_pair = r_new[ii] * trig_pair / lamH[ii]

        # log-likelihood at the current parameters (mean-field compensator)
        comp_trig = par.kappa * float(np.sum(r * (1.0 - np.exp(-par.omega * (T - t)))))
        expo = float(prof @ hexp)
        if mixture:
            ll = float(np.sum(np.log(lamH * LR + par.nu[cam]))
                       - par.mu.sum() * expo - par.nu.sum() * T - comp_trig)
        else:
            ll = float(np.sum(r * np.log(lamH)) - par.mu.sum() * expo - comp_trig)
        trace.append(ll)

        # ---- M-step ----------------------------------------------------
        old = par.copy()
        B_h = np.bincount(hour, P_bg, minlength=24)
        B_h = B_h + profile_pseudo * B_h.sum() * hexp / max(T, _EPS)
        prof_new = np.where(hexp > 0, B_h / np.maximum(hexp, _EPS), 0.0)
        avg = float(prof_new @ hexp) / T if T > 0 else 1.0
        prof_new = prof_new / avg if avg > 0 else np.ones(24)
        expo_new = float(prof_new @ hexp)
        B_c = np.bincount(cam, P_bg, minlength=C)
        mu_bar = B_c.sum() / max(C * expo_new, _EPS)
        mu_new = (B_c + shrink_days * mu_bar) / max(expo_new + shrink_days, _EPS)
        S = float(P_pair.sum())
        omega_new = S / float(np.sum(P_pair * dt)) if S > 0 and np.sum(P_pair * dt) > 0 \
            else par.omega
        denom = float(np.sum(r_new * (1.0 - np.exp(-omega_new * (T - t)))))
        kappa_new = min(S / denom, 0.99) if denom > 0 else 0.0
        sigma_new = par.sigma_m
        if fit_sigma and S > 0:
            W = np.zeros((C, C))
            np.add.at(W, (cam[ii], cam[jj]), P_pair)
            nz = W > 0

            def negQ(log_s: float) -> float:
                Ks = spatial_kernel(D, math.exp(log_s))
                return -float(np.sum(W[nz] * np.log(np.maximum(Ks[nz], 1e-300))))

            from scipy.optimize import minimize_scalar
            res = minimize_scalar(negQ, bounds=(math.log(sigma_bounds[0]),
                                                math.log(sigma_bounds[1])),
                                  method="bounded", options={"xatol": 1e-3})
            sigma_new = float(math.exp(res.x))
        if mixture:
            F_c = np.bincount(cam, 1.0 - r_new, minlength=C)
            nu_bar = F_c.sum() / max(C * T, _EPS)
            nu_new = (F_c + shrink_days * nu_bar) / (T + shrink_days)
        else:
            nu_new = None
        par = HawkesParams(mu=mu_new, hour_profile=prof_new, kappa=kappa_new,
                           omega=omega_new, sigma_m=sigma_new, nu=nu_new)
        r = r_new

        delta = max(
            abs(par.kappa - old.kappa),
            abs(math.log(max(par.omega, _EPS)) - math.log(max(old.omega, _EPS))),
            abs(math.log(par.sigma_m) - math.log(old.sigma_m)),
            abs(par.mu.sum() - old.mu.sum()) / max(old.mu.sum(), _EPS),
        )
        if delta < tol:
            converged = True
            break
    return HawkesFit(mode=mode, params=par, r=r, loglik_trace=trace,
                     n_iter=it, converged=converged)


# ---------------------------------------------------------------------------
# Forecasting and scoring
# ---------------------------------------------------------------------------


def _history_terms(fit: HawkesFit, stream: EventStream, D: np.ndarray):
    K = spatial_kernel(D, fit.params.sigma_m)
    return K, fit.r, stream.t, stream.cam


def expected_counts(fit: HawkesFit, stream: EventStream, D: np.ndarray,
                    horizon_days: float) -> np.ndarray:
    """Expected REAL events per camera in [T, T + horizon), history = stream."""
    par = fit.params
    K, r, t, cam = _history_terms(fit, stream, D)
    T = stream.T
    expo = float(par.hour_profile @ _hour_exposure(T, T + horizon_days))
    base = par.mu * expo
    w = r * par.kappa * (np.exp(-par.omega * (T - t))
                         - np.exp(-par.omega * (T + horizon_days - t)))
    trig = K[:, cam] @ w if len(t) else np.zeros(len(par.mu))
    return base + trig


def predictive_loglik(fit: HawkesFit, history: EventStream, target: EventStream,
                      D: np.ndarray) -> Dict[str, float]:
    """Log-likelihood of `target` events (times relative to the END of
    `history`) under the fitted model, using fit-period history only."""
    par = fit.params
    K, r, th, ch = _history_terms(fit, history, D)
    T, H = history.T, target.T
    tt = target.t + T
    lam = par.mu[target.cam] * par.hour_profile[_hour_index(tt)]
    if len(th) and len(tt):
        lag = tt[:, None] - th[None, :]
        g = np.where(lag > 0, par.omega * np.exp(-par.omega * np.maximum(lag, 0)), 0.0)
        lam = lam + par.kappa * np.sum(g * r[None, :] * K[target.cam][:, ch], axis=1)
    comp = float(expected_counts(fit, history, D, H).sum())
    ll = float(np.sum(np.log(np.maximum(lam, _EPS)))) - comp
    return {"loglik": ll, "per_event": ll / max(target.n, 1), "n": target.n}


def hit_rate(scores: np.ndarray, target_cam: np.ndarray,
             fractions: Sequence[float] = (0.1, 0.2)) -> Dict[str, float]:
    """Share of target events at the top-f cameras, and PAI = hit / f.

    Cameras are treated as equal-area units; on a real network weight by the
    street length each camera covers before reporting PAI.
    """
    C = len(scores)
    order = np.argsort(-scores, kind="stable")
    counts = np.bincount(target_cam, minlength=C)
    out: Dict[str, float] = {}
    tot = counts.sum()
    for f in fractions:
        k = max(1, int(round(f * C)))
        h = counts[order[:k]].sum() / tot if tot else float("nan")
        out[f"hit@{int(f * 100)}"] = float(h)
        out[f"pai@{int(f * 100)}"] = float(h / (k / C)) if tot else float("nan")
    return out


def event_classification(r: np.ndarray, real: np.ndarray) -> Dict[str, float]:
    """How well P(real) separates real from false detections."""
    from scipy.stats import rankdata

    r = np.asarray(r, float)
    real = np.asarray(real, bool)
    pos, neg = r[real], r[~real]
    auc = float("nan")
    if len(pos) and len(neg):
        rk = rankdata(np.concatenate([pos, neg]))
        auc = float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                    / (len(pos) * len(neg)))
    return {"auc": auc, "brier": float(np.mean((r - real) ** 2)),
            "mean_r_real": float(pos.mean()) if len(pos) else float("nan"),
            "mean_r_false": float(neg.mean()) if len(neg) else float("nan")}


# ---------------------------------------------------------------------------
# Real-incident variant: real event times/places + synthetic detector noise
# ---------------------------------------------------------------------------


def stream_from_incidents(network: RoadNetwork, camera_ids: Sequence[str],
                          incidents, t0_unix: float, t1_unix: float,
                          radius_m: float = 60.0) -> EventStream:
    """Real incidents within `radius_m` of a camera -> exact events at it."""
    from scipy.spatial import cKDTree

    from ..geo.benchmark import project_latlng

    xy = np.array([[network.cameras[c].x, network.cameras[c].y] for c in camera_ids])
    tree = cKDTree(xy)
    ts, cs = [], []
    for inc in incidents:
        if not (t0_unix <= inc.timestamp < t1_unix):
            continue
        x, y = project_latlng(network, inc.lat, inc.lng)
        d, j = tree.query([x, y])
        if d <= radius_m:
            for _ in range(max(1, int(inc.count))):
                ts.append((inc.timestamp - t0_unix) / 86400.0)
                cs.append(int(j))
    T = (t1_unix - t0_unix) / 86400.0
    return EventStream(np.asarray(ts), np.asarray(cs, np.int64), np.ones(len(ts)),
                       T, list(camera_ids), np.ones(len(ts), bool))


def default_true_params(C: int, rng: np.random.Generator,
                        mu_total_per_day: float = 3.0, kappa: float = 0.5,
                        omega: float = 1.5, sigma_m: float = 250.0) -> HawkesParams:
    """A plausible ground truth for the simulation study: concentrated
    background (log-normal across cameras), evening-peaked hour profile."""
    w = rng.lognormal(0.0, 1.0, size=C)
    mu = mu_total_per_day * w / w.sum()
    h = np.arange(24)
    prof = 1.0 + 0.8 * np.cos(2 * np.pi * (h - 21) / 24.0)
    prof = prof / prof.mean()
    return HawkesParams(mu=mu, hour_profile=prof, kappa=kappa, omega=omega,
                        sigma_m=sigma_m)
