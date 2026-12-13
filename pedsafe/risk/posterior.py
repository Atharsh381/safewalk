"""
Confusion-aware, freshness-discounted camera risk posteriors.

Gap-analysis items N1 (classifier as a noisy sensor) and N3 (freshness by
count discounting). The legacy engine (scoring.compute_camera_risks) is kept
untouched as the baseline; this module is an alternative with the same
inputs (Detections) and an output that can be converted back to CameraRisk,
so the router and explanation layer keep working.

MODEL
-----
For clip i with (calibrated) predicted-class distribution q_i(k), validation
confusion matrix C[y, k] = P(pred = k | true = y) and deployment prior pi(y),
the soft TRUE-class evidence is Bayes' rule applied per predicted class:

    e_i(y) = sum_k q_i(k) * C[y,k] pi(y) / sum_y' C[y',k] pi(y')

Counts are discounted by age (N3), w_i = 0.5 ** (age_i / h), and added to a
Dirichlet prior alpha0 = prior_strength * pi:

    alpha_c(y) = alpha0(y) + sum_i w_i * count_i * e_i(y)
    theta_c ~ Dirichlet(alpha_c)

theta_c is the camera's per-clip true-class mix. With severity s(y) the
per-clip severity rate x_c = s . theta_c has closed-form moments

    m = alpha / A,  A = sum(alpha)
    mu_c  = s . m
    var_c = (s^2 . m - mu_c^2) / (A + 1)

Because discounting shrinks A, a camera with only stale evidence has a
larger variance -- it drifts back to "unknown", not to "safe".

ASSUMPTIONS YOU MUST STATE IN THE PAPER
---------------------------------------
* The deployment prior pi is an assumption. UCF-Crime's class balance is
  not a street's. `prior_normal_share` sets the Normal share of pi; the rest
  follows the calibration artefact's crime-class frequencies. Run the
  "prior shift" stress test in the experimental design.
* The confusion matrix is measured on UCF-Crime validation clips and is
  assumed to transfer to deployment footage. It probably does not transfer
  perfectly (domain shift). That is a limitation, not a solved problem.
"""

from __future__ import annotations

import heapq
import math
import warnings
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from ..config import RiskConfig, UncertaintyConfig
from ..detection.calibration import CalibrationArtifact
from ..taxonomy import NORMAL_CLASS, UCF_CRIME_CLASSES, severity_of
from .scoring import CameraRisk, Detection, _resolve_kappa, decay_factor, saturate

_SECONDS_PER_DAY = 86_400.0


# ---------------------------------------------------------------------------
# Sensor model
# ---------------------------------------------------------------------------


@dataclass
class SensorModel:
    """P(true class | predicted class) plus everything needed to use it."""

    class_names: List[str]
    C: np.ndarray  # (n, n) rows = true, cols = predicted
    prior: np.ndarray  # deployment prior pi(y)
    severity: np.ndarray  # s(y)

    def __post_init__(self) -> None:
        self.index = {c: i for i, c in enumerate(self.class_names)}
        joint = self.C * self.prior[:, None]  # P(true=y, pred=k)
        col = joint.sum(axis=0, keepdims=True)
        # P(true=y | pred=k). A predicted class never produced on validation
        # has a zero column; fall back to the prior for it.
        with np.errstate(invalid="ignore", divide="ignore"):
            post = np.where(col > 0, joint / np.where(col > 0, col, 1.0),
                            self.prior[:, None])
        self.P_true_given_pred = post

    @classmethod
    def from_artifact(
        cls,
        art: CalibrationArtifact,
        prior_normal_share: Optional[float] = None,
    ) -> "SensorModel":
        names = list(art.class_names)
        if NORMAL_CLASS not in names:
            raise ValueError("Calibration classes must include 'Normal'")
        prior = art.prior()
        if prior_normal_share is not None:
            if not 0.0 < prior_normal_share < 1.0:
                raise ValueError("prior_normal_share must be in (0, 1)")
            ni = names.index(NORMAL_CLASS)
            crime = prior.copy()
            crime[ni] = 0.0
            crime = crime / crime.sum() if crime.sum() > 0 else crime
            prior = crime * (1.0 - prior_normal_share)
            prior[ni] = prior_normal_share
        sev = np.array([severity_of(c) for c in names], dtype=np.float64)
        return cls(class_names=names, C=art.C, prior=prior, severity=sev)

    # -- per-detection -------------------------------------------------------

    def predicted_vector(self, det: Detection) -> np.ndarray:
        """q_i(k): the detection's predicted-class distribution.

        Uses the stored probability vector when present. Legacy detections
        without one are reconstructed as `confidence` on the recorded class
        and the remainder spread evenly -- an explicit, weaker approximation.
        """
        n = len(self.class_names)
        if det.probs:
            q = np.zeros(n)
            for name, p in det.probs.items():
                j = self.index.get(name)
                if j is not None:
                    q[j] = max(0.0, float(p))
            s = q.sum()
            if s > 0:
                return q / s
        j = self.index.get(det.crime_type)
        if j is None:
            raise ValueError(
                f"Detection class '{det.crime_type}' is not in the calibration "
                f"classes {self.class_names}. Re-map the classes first "
                "(e.g. the Random Forest 13-class vs the 8-class detector)."
            )
        conf = min(max(det.confidence, 0.0), 1.0)
        q = np.full(n, (1.0 - conf) / max(n - 1, 1))
        q[j] = conf
        return q

    def true_class_evidence(self, det: Detection) -> np.ndarray:
        """e_i(y): soft count of the TRUE class for one clip (sums to 1)."""
        return self.P_true_given_pred @ self.predicted_vector(det)


def sensor_from_config(
    ucfg: Optional[UncertaintyConfig] = None,
    class_names: Optional[Sequence[str]] = None,
) -> SensorModel:
    """The sensor model a config asks for.

    With `calibration_path` set, the validation-fitted artefact. Without it,
    an identity confusion matrix over `class_names` (default: the 8-class
    detector's classes), i.e. the classifier's probabilities are trusted
    as-is -- the honest fallback, stated in UncertaintyConfig.
    """
    ucfg = ucfg or UncertaintyConfig()
    if ucfg.calibration_path:
        art = CalibrationArtifact.load(ucfg.calibration_path)
    else:
        art = CalibrationArtifact.identity(list(class_names or UCF_CRIME_CLASSES))
    return SensorModel.from_artifact(art, ucfg.prior_normal_share)


# ---------------------------------------------------------------------------
# Per-camera posterior
# ---------------------------------------------------------------------------


@dataclass
class CameraPosterior:
    camera_id: str
    class_names: List[str]
    alpha: np.ndarray
    alpha0: np.ndarray
    severity: np.ndarray
    n_clips: int
    newest_age_days: Optional[float]
    contributors: List[Tuple[Detection, float]] = field(default_factory=list)

    @property
    def A(self) -> float:
        return float(self.alpha.sum())

    @property
    def effective_count(self) -> float:
        """Discounted number of clips behind this posterior (excl. prior)."""
        return float(self.alpha.sum() - self.alpha0.sum())

    @property
    def mean_class_mix(self) -> np.ndarray:
        return self.alpha / self.A

    @property
    def mu(self) -> float:
        return float(self.severity @ self.mean_class_mix)

    @property
    def var(self) -> float:
        m = self.mean_class_mix
        mu = self.severity @ m
        return float(max(0.0, (self.severity ** 2 @ m - mu * mu) / (self.A + 1.0)))

    @property
    def sd(self) -> float:
        return math.sqrt(self.var)

    @property
    def p_crime(self) -> float:
        """Posterior mean probability that a clip here is not Normal."""
        i = self.class_names.index(NORMAL_CLASS)
        return float(1.0 - self.mean_class_mix[i])

    @property
    def is_observed(self) -> bool:
        return self.n_clips > 0

    def sample_rates(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """n draws of x = s . theta, theta ~ Dirichlet(alpha)."""
        g = rng.gamma(self.alpha[None, :], 1.0, size=(n, len(self.alpha)))
        theta = g / g.sum(axis=1, keepdims=True)
        return theta @ self.severity

    def dominant_crime(self) -> Optional[str]:
        m = self.mean_class_mix * self.severity
        i = int(np.argmax(m))
        return None if m[i] <= 0 else self.class_names[i]


def compute_camera_posteriors(
    detections: Sequence[Detection],
    sensor: SensorModel,
    ucfg: Optional[UncertaintyConfig] = None,
    rcfg: Optional[RiskConfig] = None,
    now: Optional[float] = None,
    known_cameras: Optional[Iterable[str]] = None,
) -> Dict[str, CameraPosterior]:
    """Detections -> one Dirichlet posterior per camera (N1 + N3)."""
    ucfg = ucfg or UncertaintyConfig()
    rcfg = rcfg or RiskConfig()
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    alpha0 = ucfg.prior_strength * sensor.prior

    alpha: Dict[str, np.ndarray] = {}
    n_clips: Dict[str, int] = {}
    newest: Dict[str, float] = {}
    contrib: Dict[str, List[Tuple[Detection, float]]] = {}

    def ensure(cid: str) -> None:
        if cid not in alpha:
            alpha[cid] = alpha0.copy()
            n_clips[cid] = 0
            contrib[cid] = []

    for cid in known_cameras or []:
        ensure(cid)

    skipped = 0
    for det in detections:
        age = det.age_days(now)
        if age > rcfg.max_age_days:
            continue
        try:
            e = sensor.true_class_evidence(det)
        except ValueError:
            skipped += 1
            continue
        cid = det.camera_id
        ensure(cid)
        reps = max(1, int(det.count))
        w = decay_factor(age, ucfg.count_half_life_days)
        alpha[cid] += w * reps * e
        n_clips[cid] += reps
        newest[cid] = min(newest.get(cid, age), age)
        sev_contrib = float(w * reps * (e @ sensor.severity))
        if det.is_crime and sev_contrib > 0:
            contrib[cid].append((det, sev_contrib))

    if skipped:
        warnings.warn(f"{skipped} detections had classes outside the sensor "
                      "model and were skipped")

    return {
        cid: CameraPosterior(
            camera_id=cid, class_names=sensor.class_names, alpha=a,
            alpha0=alpha0, severity=sensor.severity, n_clips=n_clips[cid],
            newest_age_days=newest.get(cid), contributors=contrib[cid],
        )
        for cid, a in alpha.items()
    }


def resolve_posterior_kappa(
    posteriors: Dict[str, CameraPosterior], rcfg: Optional[RiskConfig] = None
) -> float:
    """Saturation constant from the observed cameras' posterior means.

    Same rule as the legacy auto-calibration (scoring._resolve_kappa), applied
    to mu_c of OBSERVED cameras only, so both engines produce a relative index
    on the same footing.
    """
    rcfg = rcfg or RiskConfig()
    intensity = {cid: p.mu for cid, p in posteriors.items() if p.is_observed}
    return _resolve_kappa(intensity, rcfg)


def posteriors_to_camera_risks(
    posteriors: Dict[str, CameraPosterior], kappa: float
) -> Dict[str, CameraRisk]:
    """Adapter so RiskField-based code (explanations, UI) keeps working.

    `risk` is g(mu); unobserved cameras get 0 (the background prior of the
    network field covers them instead).
    """
    out: Dict[str, CameraRisk] = {}
    for cid, p in posteriors.items():
        out[cid] = CameraRisk(
            camera_id=cid,
            risk=saturate(p.mu, kappa) if p.is_observed else 0.0,
            evidence=sum(w for _, w in p.contributors),
            exposure=p.effective_count,
            n_detections=len(p.contributors),
            n_clips=p.n_clips,
            contributors=list(p.contributors),
        )
    return out


# ---------------------------------------------------------------------------
# Incremental (live) posteriors
# ---------------------------------------------------------------------------


@dataclass
class _Item:
    """One accepted clip, kept until it leaves the evidence window."""

    ts: float  # clip timestamp: decides expiry and evidence age
    t_w: float  # time its discount is measured from: min(ts, valuation time)
    ev: np.ndarray  # reps * e_i(y), undiscounted soft true-class counts
    reps: int
    sev: float  # reps * (e_i . s), undiscounted, for explanations
    crime: bool
    det: Detection


class _CameraState:
    __slots__ = ("S", "items", "n_clips")

    def __init__(self, n_classes: int):
        self.S = np.zeros(n_classes)  # sum_i w_i(t_v) * ev_i over items
        self.items: Deque[_Item] = deque()  # sorted by ts
        self.n_clips = 0


class IncrementalPosteriors:
    """Per-camera Dirichlet posteriors under appends and expiry (Problem A).

    Same model as `compute_camera_posteriors`, maintained as a running sum so
    a new clip or an expired clip touches ONE camera:

        alpha_c(y) = alpha0(y) + S_c(y),   S_c = sum_i w_i * reps_i * e_i(y)
        w_i = 0.5 ** ((t_v - min(ts_i, t_v)) / h)

    t_v is the VALUATION TIME shared by every camera. Anchoring all weights
    at t_v keeps every exponent <= 0 (no overflow, no rebasing) and makes an
    append or an expiry a single vector add/subtract:

        add(det)      O(n_classes + log N)   (O(n_c) if it arrives out of order)
        expire(now)   O(n_classes + log N) per expired clip
        revalue(t)    O(N) -- exact resync of every camera at a new t_v

    Evidence membership is decided at the CURRENT time (a clip leaves when it
    is older than `window_s`); discount weights are valued at t_v. A clip
    newer than t_v counts at full weight until the next revaluation. Between
    revaluations, therefore, cameras without new clips keep their t_v
    discount: the caller (LiveEngine) revalues when `drift(now)` exceeds
    `UncertaintyConfig.revalue_drift_tol`. Immediately after `revalue(t)` the
    state equals `compute_camera_posteriors(items, now=t)` up to float
    rounding (tested).

    When a camera's last clip expires its sum is reset to exactly zero, so
    its posterior is exactly alpha0 again -- not a value that drifted near it
    through repeated add/subtract.

    Not thread-safe on its own; LiveEngine serialises access under its lock.
    """

    def __init__(
        self,
        sensor: SensorModel,
        ucfg: Optional[UncertaintyConfig] = None,
        rcfg: Optional[RiskConfig] = None,
        window_s: Optional[float] = None,
        known_cameras: Iterable[str] = (),
        valuation_time: Optional[float] = None,
    ):
        self.sensor = sensor
        self.ucfg = ucfg or UncertaintyConfig()
        self.rcfg = rcfg or RiskConfig()
        self.window_s = (float(window_s) if window_s is not None
                         else self.rcfg.max_age_days * _SECONDS_PER_DAY)
        self.h_s = self.ucfg.count_half_life_days * _SECONDS_PER_DAY
        self.alpha0 = self.ucfg.prior_strength * sensor.prior
        self.t_v: Optional[float] = valuation_time
        self._n = len(sensor.class_names)
        self._cams: Dict[str, _CameraState] = {}
        self._heap: List[Tuple[float, int, str]] = []  # (ts, seq, camera)
        self._seq = 0
        self.n_skipped = 0
        for cid in known_cameras:
            self._state(cid)

    # -- helpers -------------------------------------------------------------

    def _state(self, cid: str) -> _CameraState:
        st = self._cams.get(cid)
        if st is None:
            st = self._cams[cid] = _CameraState(self._n)
        return st

    def _w(self, t_w: float) -> float:
        if self.h_s <= 0 or self.t_v is None:
            return 1.0
        return 0.5 ** (max(0.0, self.t_v - t_w) / self.h_s)

    @property
    def cameras(self) -> List[str]:
        return list(self._cams)

    @property
    def n_items(self) -> int:
        return len(self._heap)

    def n_clips(self, cid: str) -> int:
        st = self._cams.get(cid)
        return st.n_clips if st else 0

    # -- updates -------------------------------------------------------------

    def add(self, det: Detection, now: float) -> Optional[str]:
        """Add one clip. Returns its camera id (now dirty), or None if the
        clip was rejected: already outside the window, or a class the sensor
        model does not know (counted in `n_skipped`, like the batch path)."""
        if self.t_v is None:
            self.t_v = float(now)
        ts = float(det.timestamp)
        if ts < now - self.window_s:
            return None
        try:
            e = self.sensor.true_class_evidence(det)
        except ValueError:
            self.n_skipped += 1
            return None
        reps = max(1, int(det.count))
        ev = reps * e
        t_w = min(ts, self.t_v)
        it = _Item(ts=ts, t_w=t_w, ev=ev, reps=reps,
                   sev=float(ev @ self.sensor.severity),
                   crime=det.is_crime, det=det)
        st = self._state(det.camera_id)
        st.S += self._w(t_w) * ev
        st.n_clips += reps
        if not st.items or ts >= st.items[-1].ts:
            st.items.append(it)
        else:  # late arrival: walk back from the newest end
            i = len(st.items) - 1
            while i >= 0 and st.items[i].ts > ts:
                i -= 1
            st.items.insert(i + 1, it)
        heapq.heappush(self._heap, (ts, self._seq, det.camera_id))
        self._seq += 1
        return det.camera_id

    def expire(self, now: float) -> Set[str]:
        """Drop every clip older than the window. Returns dirty cameras."""
        cutoff = now - self.window_s
        dirty: Set[str] = set()
        while self._heap and self._heap[0][0] < cutoff:
            _, _, cid = heapq.heappop(self._heap)
            st = self._cams[cid]
            # The camera's oldest clip is <= the popped timestamp, so it is
            # also outside the window; one heap entry per clip keeps counts
            # consistent.
            it = st.items.popleft()
            st.n_clips -= it.reps
            if st.items:
                st.S -= self._w(it.t_w) * it.ev
                np.maximum(st.S, 0.0, out=st.S)  # rounding only
            else:
                st.S[:] = 0.0  # exact reversion to alpha0
                st.n_clips = 0
            dirty.add(cid)
        return dirty

    def drift(self, now: float) -> float:
        """Share by which counts valued at t_v would shrink if revalued now."""
        if self.t_v is None or self.h_s <= 0:
            return 0.0
        return 1.0 - 0.5 ** (max(0.0, now - self.t_v) / self.h_s)

    def revalue(self, t_v: float) -> None:
        """Move the valuation time and resync every camera exactly."""
        self.t_v = float(t_v)
        for st in self._cams.values():
            st.S = np.zeros(self._n)
            for it in st.items:
                it.t_w = min(it.ts, self.t_v)
                st.S += self._w(it.t_w) * it.ev

    # -- reads ---------------------------------------------------------------

    def posterior(self, cid: str) -> CameraPosterior:
        st = self._state(cid)
        newest = None
        if st.items and self.t_v is not None:
            newest = max(0.0, (self.t_v - st.items[-1].ts) / _SECONDS_PER_DAY)
        contrib: List[Tuple[Detection, float]] = []
        for it in st.items:
            if it.crime:
                w = self._w(it.t_w) * it.sev
                if w > 0:
                    contrib.append((it.det, w))
        return CameraPosterior(
            camera_id=cid, class_names=self.sensor.class_names,
            alpha=self.alpha0 + st.S, alpha0=self.alpha0,
            severity=self.sensor.severity, n_clips=st.n_clips,
            newest_age_days=newest, contributors=contrib,
        )

    def newest_timestamp(self, cid: str) -> Optional[float]:
        st = self._cams.get(cid)
        return st.items[-1].ts if st and st.items else None

    def snapshot(self) -> Dict[str, CameraPosterior]:
        return {cid: self.posterior(cid) for cid in self._cams}

    def detections(self) -> List[Detection]:
        """Every clip currently in the window (for batch cross-checks)."""
        return [it.det for st in self._cams.values() for it in st.items]
