"""
The risk engine: detections in, a continuous risk field over the city out.

THE PROBLEM THIS SOLVES
-----------------------
The detector gives us a stream of discrete, noisy, timestamped events:

    cam_04, 2026-08-19 21:14, "Assault", p=0.91
    cam_04, 2026-08-19 21:14, "Normal",  p=0.88
    cam_11, 2026-08-17 03:02, "Vandalism", p=0.64
    ...

The router needs something completely different: a number in [0, 1] for
*every point in the city*, including the thousands of points no camera can
see. Getting from one to the other is three separate questions, and the code
below answers them one at a time rather than in a single unreadable formula.

    Q1. How much does one detection count?      -> evidence weighting
    Q2. How risky is one camera's location?     -> evidence to risk
    Q3. How risky is a point between cameras?   -> spatial interpolation

--------------------------------------------------------------------------
Q1. HOW MUCH DOES ONE DETECTION COUNT?
--------------------------------------------------------------------------
Three factors multiply together:

    evidence(d) = confidence(d) x severity(class(d)) x decay(age(d))

  * confidence  -- the model's own probability. A 0.55 assault is half the
                   evidence of a 0.99 assault. Using the probability rather
                   than a hard yes/no means detector uncertainty propagates
                   into the risk map instead of being thrown away.
  * severity    -- see taxonomy.py. A shoplifting is not a shooting.
  * decay       -- 0.5 ** (age_days / half_life). Crime evidence goes stale;
                   an assault last night matters more than one last month.
                   Exponential decay is the standard choice: it is memoryless,
                   has exactly one interpretable parameter (the half-life),
                   and never goes negative.

--------------------------------------------------------------------------
Q2. HOW RISKY IS ONE CAMERA'S LOCATION?
--------------------------------------------------------------------------
Sum the evidence at that camera:  S = sum of evidence(d) over its detections.

S is unbounded, and risk must live in [0, 1], so we need a squashing function.
We use the saturating exponential

    risk = 1 - exp(-x / kappa)

because it has the three properties we actually want:
  * bounded in [0, 1)      -- no clipping, no weird edge cases
  * strictly increasing    -- more crime always means more risk
  * diminishing returns    -- the 5th assault on a corner changes a
                              pedestrian's decision far less than the 1st did

There is one more subtlety. A camera that has been running for a year will
accumulate more evidence than one installed yesterday, purely from being
switched on longer. Comparing raw sums would rank cameras by uptime rather
than danger. So the default mode divides by *exposure* -- the decayed count of
clips that camera has actually processed -- turning the sum into a rate:

    rate = S / max(E, min_exposure)     ->     risk = 1 - exp(-rate / kappa)

`min_exposure` is the small-sample guard. Without it, a camera that has seen
exactly two clips, one of which was a shooting, reports a rate of 0.5 and a
risk of ~0.96 on a sample size of two. With it, that camera is treated as
having seen at least `min_exposure` clips, so its risk grows only as evidence
genuinely accumulates.

--------------------------------------------------------------------------
Q3. HOW RISKY IS A POINT BETWEEN CAMERAS?
--------------------------------------------------------------------------
Danger does not stop at the edge of a camera's field of view. Each camera's
risk spreads outward with a Gaussian kernel:

    k(dist) = exp(-dist^2 / (2 sigma^2))

and the nearby cameras are combined with a *noisy-OR*:

    risk(point) = 1 - (1 - prior) * product over cameras of (1 - r_c * k_c)

Noisy-OR is the right operator here, and the reason is worth stating. It is
the probability that AT LEAST ONE independent hazard materialises. That is
exactly the semantics of pedestrian risk: you are in trouble if any one of the
nearby dangers reaches you. It is bounded in [0, 1] for free, it is monotone
in every input, and two moderate nearby cameras correctly produce more risk
than either alone -- which a max would miss and a mean would dilute.

THE `prior` TERM IS NOT A ROUNDING DETAIL. It is the risk assigned to places
no camera observes. It must be greater than zero. If unobserved streets scored
0, they would be the cheapest edges in the graph and the router would send
pedestrians down every unlit alley with no camera on it -- confidently
recommending the most dangerous possible route. Absence of evidence is not
evidence of absence, and here that principle is load-bearing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..config import RiskConfig
from ..network.graph import Camera, Edge, RoadNetwork
from ..taxonomy import NORMAL_CLASS, is_crime, severity_of

_SECONDS_PER_DAY = 86_400.0


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """One clip's verdict from the detection model.

    Rows with `crime_type == "Normal"` are kept deliberately. They carry no
    evidence of danger, but they are proof the camera was watching, and that
    is what the exposure denominator in Q2 needs. Throwing them away would
    make a busy, well-monitored street look identical to one whose camera has
    only ever recorded a single incident.
    """

    camera_id: str
    timestamp: float  # unix seconds, UTC
    crime_type: str
    confidence: float
    clip_id: Optional[str] = None
    video: Optional[str] = None
    #: How many identical clips this row stands for. Normally 1. Batching many
    #: identical Normal clips into a single row with count=N keeps the
    #: exposure arithmetic exact while avoiding tens of thousands of objects
    #: that carry no information -- a camera's 240 quiet clips on a given day
    #: are one fact, not 240 facts.
    count: int = 1
    #: Full (ideally calibrated) class-probability vector, class name -> p.
    #: Optional and backwards compatible: legacy detection files have no
    #: vector and the legacy risk engine never reads it. The confusion-aware
    #: posterior (risk/posterior.py, gap N1) uses it when present.
    probs: Optional[Dict[str, float]] = None

    @property
    def is_crime(self) -> bool:
        return is_crime(self.crime_type)

    @property
    def severity(self) -> float:
        return severity_of(self.crime_type)

    def age_days(self, now: float) -> float:
        return max(0.0, (now - self.timestamp) / _SECONDS_PER_DAY)

    def when(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc)

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "crime_type": self.crime_type,
            "confidence": self.confidence,
            "clip_id": self.clip_id,
            "video": self.video,
            "count": self.count,
            **({"probs": self.probs} if self.probs is not None else {}),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        return cls(
            camera_id=d["camera_id"],
            timestamp=float(d["timestamp"]),
            crime_type=d["crime_type"],
            confidence=float(d["confidence"]),
            clip_id=d.get("clip_id"),
            video=d.get("video"),
            count=int(d.get("count", 1)),
            probs=(
                {str(k): float(v) for k, v in d["probs"].items()}
                if d.get("probs") else None
            ),
        )


# ---------------------------------------------------------------------------
# Per-camera result
# ---------------------------------------------------------------------------


@dataclass
class CameraRisk:
    """Everything we concluded about one camera, kept auditable.

    The intermediate quantities are retained on purpose. When the system
    recommends a detour, the explanation has to be able to say *why* -- and
    "because cam_04 scored 0.81" is not an explanation. "Because cam_04 saw a
    0.91-confidence assault 14 hours ago and a 0.78 fight two days ago" is.
    """

    camera_id: str
    risk: float
    evidence: float  # S: decayed, severity-weighted crime evidence
    exposure: float  # E: decayed count of clips observed
    n_detections: int  # crime detections contributing
    n_clips: int  # total clips seen (crime + normal)
    contributors: List[Tuple[Detection, float]] = field(default_factory=list)

    def top_contributors(self, k: int = 3) -> List[Tuple[Detection, float]]:
        return sorted(self.contributors, key=lambda t: -t[1])[:k]

    def dominant_crime(self) -> Optional[str]:
        """The crime type responsible for the most of this camera's risk."""
        if not self.contributors:
            return None
        by_type: Dict[str, float] = {}
        for det, w in self.contributors:
            by_type[det.crime_type] = by_type.get(det.crime_type, 0.0) + w
        return max(by_type.items(), key=lambda t: t[1])[0]


def decay_factor(age_days: float, half_life_days: float) -> float:
    """Exponential recency weight in (0, 1]. 1.0 now, 0.5 at one half-life."""
    if half_life_days <= 0:
        return 1.0
    return 0.5 ** (max(0.0, age_days) / half_life_days)


def saturate(x: float, kappa: float) -> float:
    """Map [0, inf) -> [0, 1] with diminishing returns. See Q2 above.

    Mathematically the range is [0, 1) -- the value never truly reaches 1. In
    float64 it rounds to exactly 1.0 once x exceeds about 36*kappa, which is
    harmless: everything past that point is maximal risk either way.
    """
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    return 1.0 - math.exp(-max(0.0, x) / kappa)


def compute_camera_risks(
    detections: Sequence[Detection],
    cfg: Optional[RiskConfig] = None,
    now: Optional[float] = None,
    known_cameras: Optional[Iterable[str]] = None,
) -> Dict[str, CameraRisk]:
    """Answer Q1 and Q2: detections -> one risk score per camera.

    `known_cameras` lets you pass the full camera list so that cameras with
    zero detections still appear in the output with risk 0 and exposure 0,
    rather than silently vanishing.
    """
    cfg = cfg or RiskConfig()
    now = now if now is not None else datetime.now(timezone.utc).timestamp()

    evidence: Dict[str, float] = {}
    exposure: Dict[str, float] = {}
    n_det: Dict[str, int] = {}
    n_clips: Dict[str, int] = {}
    contributors: Dict[str, List[Tuple[Detection, float]]] = {}

    for cam_id in known_cameras or []:
        evidence.setdefault(cam_id, 0.0)
        exposure.setdefault(cam_id, 0.0)
        n_det.setdefault(cam_id, 0)
        n_clips.setdefault(cam_id, 0)
        contributors.setdefault(cam_id, [])

    for det in detections:
        age = det.age_days(now)
        if age > cfg.max_age_days:
            continue  # too stale to mean anything
        w = decay_factor(age, cfg.half_life_days)

        cid = det.camera_id
        reps = max(1, int(det.count))
        # Every clip, crime or not, is evidence the camera was watching.
        exposure[cid] = exposure.get(cid, 0.0) + w * reps
        n_clips[cid] = n_clips.get(cid, 0) + reps
        evidence.setdefault(cid, 0.0)
        n_det.setdefault(cid, 0)
        contributors.setdefault(cid, [])

        if not det.is_crime:
            continue

        # Clamp the confidence. It should already be a softmax probability,
        # but detections can also arrive from a hand-edited JSON file or a
        # differently-calibrated model, and a value above 1 would silently
        # inflate that camera's evidence rather than failing visibly.
        conf = min(max(det.confidence, 0.0), 1.0)
        contribution = conf * det.severity * w * reps
        if contribution <= 0:
            continue
        evidence[cid] += contribution
        n_det[cid] += reps
        contributors[cid].append((det, contribution))

    # --- intensity per camera ---------------------------------------------
    if cfg.mode == "saturating_rate":
        intensity = {
            cid: S / max(exposure.get(cid, 0.0), cfg.min_exposure_clips)
            for cid, S in evidence.items()
        }
    elif cfg.mode == "saturating_count":
        intensity = dict(evidence)
    else:
        raise ValueError(
            f"Unknown risk mode '{cfg.mode}'. "
            "Expected 'saturating_rate' or 'saturating_count'."
        )

    kappa = _resolve_kappa(intensity, cfg)

    out: Dict[str, CameraRisk] = {}
    for cid, S in evidence.items():
        E = exposure.get(cid, 0.0)
        risk = saturate(intensity[cid], kappa)
        out[cid] = CameraRisk(
            camera_id=cid,
            risk=risk,
            evidence=S,
            exposure=E,
            n_detections=n_det.get(cid, 0),
            n_clips=n_clips.get(cid, 0),
            contributors=contributors.get(cid, []),
        )
    return out


def _resolve_kappa(intensity: Dict[str, float], cfg: RiskConfig) -> float:
    """Choose the saturation constant. See RiskConfig.calibration.

    Under auto-calibration kappa is the `calibration_percentile` of the
    non-zero camera intensities, so a camera at that percentile of the fleet
    scores ~0.63 and the distribution of risk spans a usable range no matter
    what units the intensities happen to be in.

    Guards, in order:
      * If calibration is "fixed", nothing is inferred.
      * If fewer than 3 cameras have any crime evidence at all, there is no
        distribution to calibrate against and we fall back to the fixed kappa
        rather than calibrating off one or two points.
      * If the chosen percentile is zero (most cameras clean), fall back to
        the largest non-zero intensity so the worst camera still registers.
    """
    if cfg.calibration == "fixed":
        return cfg.kappa
    if cfg.calibration != "auto":
        raise ValueError(
            f"Unknown calibration '{cfg.calibration}'. Expected 'auto' or 'fixed'."
        )

    values = sorted(v for v in intensity.values() if v > 0.0)
    if len(values) < 3:
        return cfg.kappa

    p = min(max(cfg.calibration_percentile, 0.0), 1.0)
    idx = min(len(values) - 1, int(round(p * (len(values) - 1))))
    kappa = values[idx]
    if kappa <= 0.0:
        kappa = values[-1]
    return max(kappa, 1e-12)


# ---------------------------------------------------------------------------
# The spatial risk field
# ---------------------------------------------------------------------------


@dataclass
class RiskField:
    """A continuous risk surface over the map. Answers Q3.

    This is the object the router consumes. It exposes exactly two things the
    rest of the system needs -- `risk_at(x, y)` for any point, and
    `edge_risk(edge)` for any street segment -- plus `coverage_at`, which the
    explanation layer uses to be honest about blind spots.
    """

    network: RoadNetwork
    camera_risks: Dict[str, CameraRisk]
    cfg: RiskConfig = field(default_factory=RiskConfig)

    # Precomputed (camera, risk) pairs, skipping zero-risk cameras entirely.
    _active: List[Tuple[Camera, float]] = field(default_factory=list, repr=False)
    _edge_cache: Dict[int, float] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._active = []
        for cam_id, cr in self.camera_risks.items():
            cam = self.network.cameras.get(cam_id)
            if cam is None or cr.risk <= 1e-9:
                continue
            self._active.append((cam, cr.risk))

    # -- kernel -------------------------------------------------------------

    def _kernel(self, dist_m: float) -> float:
        """Gaussian influence weight, hard-cut beyond the cutoff radius."""
        if dist_m >= self.cfg.influence_cutoff_m:
            return 0.0
        s = self.cfg.influence_sigma_m
        return math.exp(-(dist_m * dist_m) / (2.0 * s * s))

    # -- point queries ------------------------------------------------------

    def risk_at(self, x: float, y: float) -> float:
        """Risk in [0, 1] at an arbitrary point on the map."""
        prior = self.cfg.unobserved_prior
        mode = self.cfg.combine

        if mode == "noisy_or":
            # Probability that at least one nearby hazard reaches this point.
            survive = 1.0 - prior  # probability nothing bad happens
            for cam, r in self._active:
                k = self._kernel(math.hypot(cam.x - x, cam.y - y))
                if k <= 0.0:
                    continue
                survive *= 1.0 - r * k
            return _clamp01(1.0 - survive)

        if mode == "max":
            best = prior
            for cam, r in self._active:
                k = self._kernel(math.hypot(cam.x - x, cam.y - y))
                if k > 0.0:
                    best = max(best, r * k)
            return _clamp01(best)

        if mode == "weighted_mean":
            num = 0.0
            den = 0.0
            for cam, r in self._active:
                k = self._kernel(math.hypot(cam.x - x, cam.y - y))
                if k > 0.0:
                    num += r * k
                    den += k
            observed = num / den if den > 1e-12 else 0.0
            cov = self.coverage_at(x, y)
            # Blend toward the prior where coverage is thin.
            return _clamp01(cov * observed + (1.0 - cov) * prior)

        raise ValueError(
            f"Unknown combine mode '{mode}'. "
            "Expected 'noisy_or', 'max' or 'weighted_mean'."
        )

    def coverage_at(self, x: float, y: float) -> float:
        """How well-observed this point is, in [0, 1].

        Independent of how dangerous it is. A point can be perfectly covered
        and perfectly safe. This exists so the explanation can distinguish
        "we watched this street and it is fine" from "nobody is watching this
        street at all" -- two very different things to tell a pedestrian.
        """
        survive = 1.0
        for cam, _ in self._active:
            survive *= 1.0 - self._kernel(math.hypot(cam.x - x, cam.y - y))
        # Cameras with zero risk still provide coverage, so include them too.
        for cam_id, cr in self.camera_risks.items():
            if cr.risk > 1e-9:
                continue
            cam = self.network.cameras.get(cam_id)
            if cam is None:
                continue
            survive *= 1.0 - self._kernel(math.hypot(cam.x - x, cam.y - y))
        return _clamp01(1.0 - survive)

    def dominant_camera_at(
        self, x: float, y: float
    ) -> Optional[Tuple[Camera, float, float]]:
        """The camera most responsible for the risk at this point.

        Returns (camera, its own risk, its contribution here), or None if no
        camera contributes meaningfully.

        NOT the nearest camera -- the most *influential* one, ranked by
        `risk * kernel(distance)`. The distinction matters for explanations: a
        harmless camera 30 m away is the nearest, but a severe hotspot 180 m
        away may be the actual reason a street is dangerous. Attributing the
        risk to the nearest camera would produce the nonsensical explanation
        "avoid this street because of a camera whose risk is 0.07".
        """
        best: Optional[Tuple[Camera, float, float]] = None
        for cam, r in self._active:
            k = self._kernel(math.hypot(cam.x - x, cam.y - y))
            if k <= 0.0:
                continue
            contribution = r * k
            if best is None or contribution > best[2]:
                best = (cam, r, contribution)
        return best

    def nearest_cameras(
        self, x: float, y: float, k: int = 3, only_risky: bool = True
    ) -> List[Tuple[Camera, float, float]]:
        """(camera, its risk, distance in metres), nearest first.

        Used by the explanation layer to name the reason for a detour.
        """
        rows: List[Tuple[Camera, float, float]] = []
        for cam_id, cr in self.camera_risks.items():
            if only_risky and cr.risk <= 1e-9:
                continue
            cam = self.network.cameras.get(cam_id)
            if cam is None:
                continue
            d = math.hypot(cam.x - x, cam.y - y)
            if d < self.cfg.influence_cutoff_m:
                rows.append((cam, cr.risk, d))
        rows.sort(key=lambda t: t[2])
        return rows[:k]

    # -- edge queries -------------------------------------------------------

    def edge_risk(self, edge_index: int) -> float:
        """Average risk experienced while walking one street segment.

        A segment is not a point. Sampling only its endpoints would miss a
        hotspot sitting in the middle of a long block. We integrate the risk
        along the segment with Simpson's rule on three points:

            (r_u + 4 * r_mid + r_v) / 6

        Simpson's rule is exact for any quadratic, and the Gaussian kernel is
        locally near-quadratic at this scale, so three samples buy nearly the
        accuracy of a much finer sweep for a third of the cost. Results are
        cached because Dijkstra will ask for the same edge many times.
        """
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

    def edge_risk_of(self, edge: Edge) -> float:
        idx = self.network.edge_index_between(edge.u, edge.v)
        if idx is None:
            raise KeyError(f"Edge {edge.u}-{edge.v} is not in the network")
        return self.edge_risk(idx)

    def all_edge_risks(self) -> List[float]:
        return [self.edge_risk(i) for i in range(len(self.network.edges))]

    def node_risks(self) -> Dict[str, float]:
        return {nid: self.risk_at(n.x, n.y) for nid, n in self.network.nodes.items()}

    # -- reporting ----------------------------------------------------------

    def stats(self) -> Dict[str, float]:
        risks = self.all_edge_risks()
        if not risks:
            return {}
        risks_sorted = sorted(risks)
        n = len(risks_sorted)

        def pct(p: float) -> float:
            return risks_sorted[min(n - 1, int(p * n))]

        lengths = [e.length_m for e in self.network.edges]
        total_len = sum(lengths) or 1.0
        return {
            "n_edges": float(n),
            "mean_edge_risk": sum(risks) / n,
            "length_weighted_mean_risk": sum(
                r * L for r, L in zip(risks, lengths)
            ) / total_len,
            "median_edge_risk": pct(0.50),
            "p90_edge_risk": pct(0.90),
            "max_edge_risk": risks_sorted[-1],
            "min_edge_risk": risks_sorted[0],
            "frac_edges_above_0.5": sum(1 for r in risks if r > 0.5) / n,
            "n_active_cameras": float(len(self._active)),
        }

    def hotspots(self, k: int = 5) -> List[Tuple[str, CameraRisk]]:
        """The k riskiest cameras, worst first."""
        rows = sorted(self.camera_risks.items(), key=lambda t: -t[1].risk)
        return [(cid, cr) for cid, cr in rows[:k] if cr.risk > 1e-9]


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def build_risk_field(
    network: RoadNetwork,
    detections: Sequence[Detection],
    cfg: Optional[RiskConfig] = None,
    now: Optional[float] = None,
) -> RiskField:
    """Convenience: detections -> a ready-to-route risk field."""
    cfg = cfg or RiskConfig()
    camera_risks = compute_camera_risks(
        detections, cfg=cfg, now=now, known_cameras=network.cameras.keys()
    )
    return RiskField(network=network, camera_risks=camera_risks, cfg=cfg)


# ---------------------------------------------------------------------------
# Uncertainty-aware path, re-exported here for one import location
# ---------------------------------------------------------------------------
# The implementations live in risk/posterior.py and risk/network_field.py,
# which import from this module; importing them eagerly here would be
# circular. PEP 562 lazy attributes give `from pedsafe.risk.scoring import
# NetworkRiskField` without the cycle. The legacy path above is unchanged.

_LAZY_EXPORTS = {
    "SensorModel": "posterior",
    "CameraPosterior": "posterior",
    "IncrementalPosteriors": "posterior",
    "compute_camera_posteriors": "posterior",
    "sensor_from_config": "posterior",
    "NetworkRiskField": "network_field",
    "KernelCache": "network_field",
    "build_network_risk_field": "network_field",
    "field_from_posteriors": "network_field",
}


def __getattr__(name: str):
    mod = _LAZY_EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__package__}.{mod}"), name)


def build_field_for_config(network: RoadNetwork, detections: Sequence[Detection],
                           config, now: Optional[float] = None):
    """The risk field `config.uncertainty.engine` selects.

    "legacy" (default) -> RiskField (unchanged baseline).
    "network"          -> NetworkRiskField over Dirichlet posteriors.
    """
    ucfg = getattr(config, "uncertainty", None)
    if ucfg is None or ucfg.engine == "legacy":
        return build_risk_field(network, detections, config.risk, now=now)
    from .network_field import build_network_risk_field
    from .posterior import sensor_from_config

    return build_network_risk_field(network, detections, sensor_from_config(ucfg),
                                    rcfg=config.risk, ucfg=ucfg, now=now)
