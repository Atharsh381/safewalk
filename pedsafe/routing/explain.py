"""
Route explanation: the fourth objective, and the one most projects skip.

"Recommend AND EXPLAIN a safer pedestrian route."

A route that arrives as a coloured line on a map asks the user for blind
trust. Nobody walks 300 metres further because an unexplained algorithm said
so. For the recommendation to be *usable* it has to answer three questions in
the user's own terms:

    1. What am I giving up?        -> distance and time, in metres and minutes
    2. What am I getting for it?   -> risk removed, quantified
    3. Why is that street bad?     -> the actual detections, with dates

Question 3 is the one that makes this a genuinely explainable system rather
than a scored one. The risk field is a smooth surface, but it was built from
discrete, auditable events, and the engine kept them (see CameraRisk.
contributors). So the explanation can bottom out in a fact -- "a 0.91-confidence
assault was detected there yesterday evening" -- instead of a number.

The explanation is also required to be HONEST about what it does not know.
If the recommended route passes through streets no camera observes, it says
so. A safety tool that quietly presents unmonitored as safe is worse than no
tool, because it converts ignorance into false confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from ..network.graph import Camera, RoadNetwork
from ..risk.scoring import CameraRisk, Detection, RiskField
from .dijkstra import Route, RouteComparison

# Risk bands used for plain-language descriptions. Thresholds are declared
# once, here, so the map legend, the CLI and the prose can never disagree.
RISK_BANDS: List[Tuple[float, str]] = [
    (0.15, "low"),
    (0.35, "moderate"),
    (0.55, "elevated"),
    (0.75, "high"),
    (1.01, "severe"),
]


def risk_band(risk: float) -> str:
    for threshold, label in RISK_BANDS:
        if risk < threshold:
            return label
    return "severe"


# ---------------------------------------------------------------------------
# Structured findings
# ---------------------------------------------------------------------------


@dataclass
class AvoidedHotspot:
    """A dangerous place the recommendation steers around."""

    camera: Camera
    camera_risk: CameraRisk
    detour_length_m: float  # metres of avoided street this hotspot explains
    peak_risk: float  # worst risk on the AVOIDED SEGMENTS (not the camera's own)
    top_detections: List[Tuple[Detection, float]] = field(default_factory=list)

    def sentence(self, now: Optional[float] = None, max_types: int = 3) -> str:
        """One line naming the place, its risk, and the evidence behind it.

        Detections are grouped by crime type rather than listed one by one.
        Three separate assault detections at the same corner are one fact
        about that corner -- "assaults happen here" -- and listing them
        individually reads like padding while burying the pattern.
        """
        now = now if now is not None else datetime.now(timezone.utc).timestamp()
        head = (
            f"{self.camera.name} ({self.camera.id}) — camera risk "
            f"{self.camera_risk.risk:.2f} "
            f"({risk_band(self.camera_risk.risk)})"
        )
        if not self.top_detections:
            return head + "."

        # crime type -> (count, best confidence, most recent age in days)
        grouped: Dict[str, List[float]] = {}
        freshest: Dict[str, float] = {}
        for det, _ in self.top_detections:
            grouped.setdefault(det.crime_type, []).append(det.confidence)
            age = det.age_days(now)
            freshest[det.crime_type] = min(freshest.get(det.crime_type, age), age)

        parts = []
        for crime, confs in sorted(grouped.items(), key=lambda t: -max(t[1])):
            n = len(confs)
            plural = "detection" if n == 1 else "detections"
            parts.append(
                f"{crime} ({n} {plural}, up to {max(confs):.0%} confidence, "
                f"most recent {_ago(freshest[crime])})"
            )
            if len(parts) >= max_types:
                break
        return head + " — " + "; ".join(parts) + "."


@dataclass
class RouteExplanation:
    """The full, structured 'why' behind a recommendation."""

    recommended: Route
    shortest: Route
    comparison: RouteComparison
    avoided: List[AvoidedHotspot]
    remaining_risky_segments: List[Tuple[int, float, float]]  # (edge_idx, risk, len)
    unobserved_length_m: float
    unobserved_fraction: float
    verdict: str
    narrative: str
    alternatives: List[Route] = field(default_factory=list)
    #: Scenario-based risk summaries (gap N2/N4), only with a NetworkRiskField.
    uncertainty: Optional[Dict[str, dict]] = None
    #: Contiguous unobserved runs of the recommended route (NetworkRiskField
    #: only): start_m, end_m, length_m, q10, q90 (per-metre risk interval).
    unobserved_stretches: List[dict] = field(default_factory=list)
    shortest_unobserved_fraction: float = 0.0
    #: Live-map freshness (LiveEngine.field_status), when serving live.
    field_status: Optional[dict] = None

    def to_dict(self) -> dict:
        extra = {"uncertainty": self.uncertainty} if self.uncertainty else {}
        if self.field_status is not None:
            extra["field_status"] = self.field_status
        return {
            **extra,
            "verdict": self.verdict,
            "narrative": self.narrative,
            "recommended": self.recommended.to_dict(),
            "shortest": self.shortest.to_dict(),
            "comparison": self.comparison.to_dict(),
            "avoided_hotspots": [
                {
                    "camera_id": h.camera.id,
                    "camera_name": h.camera.name,
                    "risk": round(h.peak_risk, 4),
                    "avoided_metres": round(h.detour_length_m, 1),
                    "detections": [
                        {
                            "crime_type": d.crime_type,
                            "confidence": round(d.confidence, 3),
                            "timestamp": d.timestamp,
                        }
                        for d, _ in h.top_detections
                    ],
                }
                for h in self.avoided
            ],
            "unobserved_metres": round(self.unobserved_length_m, 1),
            "unobserved_fraction": round(self.unobserved_fraction, 4),
            "unobserved_stretches": self.unobserved_stretches,
            "n_alternatives": len(self.alternatives),
        }


# ---------------------------------------------------------------------------
# Explanation builder
# ---------------------------------------------------------------------------


def explain(
    network: RoadNetwork,
    risk_field: RiskField,
    recommended: Route,
    shortest: Route,
    alternatives: Optional[Sequence[Route]] = None,
    now: Optional[float] = None,
    speed_mps: float = 1.35,
    coverage_threshold: float = 0.10,
    risky_threshold: float = 0.40,
    max_hotspots: int = 4,
    field_status: Optional[dict] = None,
) -> RouteExplanation:
    """Build the structured and narrative explanation for a recommendation.

    `field_status` (LiveEngine.field_status) adds the map's as-of time and,
    when live updates are failing, a STALE warning to the narrative.
    """
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    cmp_ = RouteComparison(shortest=shortest, candidate=recommended)

    avoided = _find_avoided_hotspots(
        network, risk_field, recommended, shortest, now, max_hotspots
    )
    remaining = _remaining_risky_segments(network, recommended, risky_threshold)
    unobs_len, unobs_frac = _unobserved_exposure(
        network, risk_field, recommended, coverage_threshold
    )
    _, sho_unobs_frac = _unobserved_exposure(
        network, risk_field, shortest, coverage_threshold
    )
    stretches: List[dict] = []
    if hasattr(risk_field, "unobserved_stretches"):
        stretches = risk_field.unobserved_stretches(recommended)
    verdict = _verdict(cmp_)
    honesty = _Honesty(
        network_field=hasattr(risk_field, "edge_observed"),
        unknown_share=_unknown_share(risk_field),
        prior=getattr(getattr(risk_field, "cfg", None), "unobserved_prior", None),
        background=(risk_field.background_interval()
                    if hasattr(risk_field, "background_interval") else None),
        rec_unobs=unobs_frac, sho_unobs=sho_unobs_frac,
        stretches=stretches, field_status=field_status,
    )
    narrative = _narrate(
        network, recommended, shortest, cmp_, avoided, remaining,
        unobs_len, unobs_frac, verdict, now, speed_mps, honesty,
    )
    uncertainty = None
    if hasattr(risk_field, "route_risk_summary"):
        uncertainty = {
            "recommended": risk_field.route_risk_summary(recommended),
            "shortest": risk_field.route_risk_summary(shortest),
        }
        narrative += "\n" + _narrate_uncertainty(uncertainty, recommended)

    return RouteExplanation(
        recommended=recommended,
        shortest=shortest,
        comparison=cmp_,
        avoided=avoided,
        remaining_risky_segments=remaining,
        unobserved_length_m=unobs_len,
        unobserved_fraction=unobs_frac,
        verdict=verdict,
        narrative=narrative,
        alternatives=list(alternatives or []),
        uncertainty=uncertainty,
        unobserved_stretches=stretches,
        shortest_unobserved_fraction=sho_unobs_frac,
        field_status=field_status,
    )


def _find_avoided_hotspots(
    network: RoadNetwork,
    risk_field: RiskField,
    recommended: Route,
    shortest: Route,
    now: float,
    max_hotspots: int,
) -> List[AvoidedHotspot]:
    """Which dangerous places does the detour actually buy us out of?

    Take the segments on the shortest route that the recommendation does NOT
    use, keep the risky ones, and attribute each to the camera that actually
    causes its risk. Attribution matters twice over: several avoided segments
    usually trace back to the same hotspot (so the user should be told about
    one bad corner, not five anonymous segments), and attributing to the
    *nearest* camera rather than the most influential one produces explanations
    that contradict themselves.
    """
    dropped = set(shortest.edge_indices) - set(recommended.edge_indices)
    if not dropped:
        return []

    by_camera: Dict[str, Dict] = {}
    for idx in dropped:
        risk = risk_field.edge_risk(idx)
        if risk < 0.20:
            continue  # not why we detoured
        edge = network.edges[idx]
        mx, my = network.edge_midpoint(edge)
        dominant = risk_field.dominant_camera_at(mx, my)
        if dominant is None:
            continue
        cam, _cam_risk, contribution = dominant
        # If the dominant camera explains almost none of this segment's risk,
        # the risk came from the unobserved-area prior instead. Saying "avoid
        # this because of camera X" would then be false.
        if contribution < 0.10:
            continue
        slot = by_camera.setdefault(
            cam.id, {"camera": cam, "length": 0.0, "peak": 0.0}
        )
        slot["length"] += edge.length_m
        slot["peak"] = max(slot["peak"], risk)

    hotspots: List[AvoidedHotspot] = []
    for cam_id, slot in by_camera.items():
        cr = risk_field.camera_risks.get(cam_id)
        if cr is None:
            continue
        hotspots.append(
            AvoidedHotspot(
                camera=slot["camera"],
                camera_risk=cr,
                detour_length_m=slot["length"],
                peak_risk=slot["peak"],
                top_detections=cr.top_contributors(8),
            )
        )
    # Worst place first, judged by the camera's own risk -- that is what the
    # user is being warned about, not the incidental peak of one segment.
    hotspots.sort(key=lambda h: (-h.camera_risk.risk, -h.detour_length_m))
    return hotspots[:max_hotspots]


def _remaining_risky_segments(
    network: RoadNetwork, route: Route, threshold: float
) -> List[Tuple[int, float, float]]:
    """Risk the recommended route still carries. Reported, not hidden."""
    out = [
        (idx, r, L)
        for idx, r, L in zip(route.edge_indices, route.edge_risks, route.edge_lengths)
        if r >= threshold
    ]
    out.sort(key=lambda t: -t[1])
    return out


def _unobserved_exposure(
    network: RoadNetwork, risk_field: RiskField, route: Route, threshold: float
) -> Tuple[float, float]:
    """Metres of the route that no camera meaningfully observes.

    With a NetworkRiskField this is its per-edge `observed` flag: coverage by
    cameras that HAVE in-window evidence. The legacy RiskField's
    `coverage_at` counts every installed camera, even one that has never
    produced a clip; that baseline behaviour is left unchanged.
    """
    total = route.length_m
    unobs = 0.0
    edge_observed = getattr(risk_field, "edge_observed", None)
    for idx, L in zip(route.edge_indices, route.edge_lengths):
        if edge_observed is not None:
            if not edge_observed(idx):
                unobs += L
            continue
        edge = network.edges[idx]
        mx, my = network.edge_midpoint(edge)
        if risk_field.coverage_at(mx, my) < threshold:
            unobs += L
    return unobs, (unobs / total if total > 0 else 0.0)


@dataclass
class _Honesty:
    """What the narrative must say about unknowns and map freshness."""

    network_field: bool
    unknown_share: float
    prior: Optional[float]
    background: Optional[Tuple[float, float]]
    rec_unobs: float
    sho_unobs: float
    stretches: List[dict]
    field_status: Optional[dict]

    def unknown(self, share: float) -> bool:
        return share >= self.unknown_share


def _unknown_share(risk_field) -> float:
    ucfg = getattr(risk_field, "ucfg", None)
    if ucfg is not None:
        return float(ucfg.unknown_route_share)
    from ..config import UncertaintyConfig

    return UncertaintyConfig().unknown_route_share


def _band_or_unknown(risk: float, unobs_share: float, h: "_Honesty") -> str:
    return "UNKNOWN — mostly no camera coverage" if h.unknown(unobs_share) else risk_band(risk)


def _verdict(cmp_: RouteComparison) -> str:
    """One-line judgement of whether the detour is worth taking.

    Deliberately willing to say the detour is NOT worth it. A recommender that
    always recommends something is not making a decision, and users work that
    out fast.
    """
    if cmp_.is_same_route:
        return "no_safer_route"
    red = cmp_.exposure_reduction_pct
    eff = cmp_.efficiency
    if red < 5.0:
        return "negligible_gain"
    if eff >= 4.0:
        return "strongly_recommended"
    if eff >= 1.5:
        return "recommended"
    if eff >= 0.7:
        return "marginal"
    return "not_worth_it"


_VERDICT_PHRASE = {
    "no_safer_route": "The shortest route is already the safest one available.",
    "negligible_gain": "A detour exists but barely helps; the shortest route is fine.",
    "strongly_recommended": "Take the safer route — the detour is excellent value.",
    "recommended": "Take the safer route — the detour is worth it.",
    "marginal": "The safer route helps, but only modestly for the extra distance.",
    "not_worth_it": "The safer route costs more distance than the safety it buys.",
}


def _narrate(
    network: RoadNetwork,
    recommended: Route,
    shortest: Route,
    cmp_: RouteComparison,
    avoided: Sequence[AvoidedHotspot],
    remaining: Sequence[Tuple[int, float, float]],
    unobs_len: float,
    unobs_frac: float,
    verdict: str,
    now: float,
    speed_mps: float,
    honesty: Optional[_Honesty] = None,
) -> str:
    """Assemble the human-readable explanation."""
    hon = honesty or _Honesty(False, 0.5, None, None, unobs_frac, 0.0, [], None)
    L = recommended.length_m
    lines: List[str] = []

    # --- headline ---------------------------------------------------------
    lines.append(_VERDICT_PHRASE[verdict])
    lines.append("")

    if cmp_.is_same_route:
        lines.append(
            f"The direct route from {recommended.source} to {recommended.target} "
            f"is {_dist(L)} ({_dur(recommended.eta_seconds(speed_mps))}), with an "
            f"average risk of {recommended.mean_risk:.2f} "
            f"({_band_or_unknown(recommended.mean_risk, hon.rec_unobs, hon)}). No "
            f"alternative path through the network reduces that risk, so the "
            f"shortest route is also the recommendation."
        )
    else:
        lines.append(
            f"Recommended route: {_dist(L)}, about "
            f"{_dur(recommended.eta_seconds(speed_mps))} on foot across "
            f"{recommended.n_segments} street segments."
        )
        lines.append(
            f"That is {_dist(abs(cmp_.extra_metres))} "
            f"({cmp_.distance_overhead_pct:+.0f}%) "
            f"{'further' if cmp_.extra_metres >= 0 else 'shorter'} than the "
            f"shortest route ({_dist(shortest.length_m)}), costing about "
            f"{_dur(abs(cmp_.extra_seconds(speed_mps)))} more walking."
        )
        lines.append(
            f"In exchange it cuts total crime-risk exposure by "
            f"{cmp_.exposure_reduction_pct:.0f}%, drops the average risk per "
            f"metre from {shortest.mean_risk:.2f} to {recommended.mean_risk:.2f}, "
            f"and lowers the worst single stretch from "
            f"{shortest.max_edge_risk:.2f} ({risk_band(shortest.max_edge_risk)}) "
            f"to {recommended.max_edge_risk:.2f} "
            f"({risk_band(recommended.max_edge_risk)})."
        )
        mostly = [name for name, share in (("the recommended route", hon.rec_unobs),
                                           ("the shortest route", hon.sho_unobs))
                  if hon.unknown(share)]
        if mostly:
            lines.append(
                f"Caution: {' and '.join(mostly)} {'is' if len(mostly) == 1 else 'are'} "
                f"mostly without camera coverage, so those averages are mostly "
                f"the background prior's expected value, not a measurement — "
                f"the risk there is UNKNOWN."
            )
        eff = cmp_.efficiency
        if eff != float("inf") and cmp_.distance_overhead_pct > 0.5:
            lines.append(
                f"Every 1% of extra walking removes {eff:.1f}% of the risk you "
                f"would otherwise be exposed to."
            )

    # --- why --------------------------------------------------------------
    if avoided:
        lines.append("")
        lines.append("It avoids:")
        for h in avoided:
            lines.append(f"  • {h.sentence(now)}")
            lines.append(
                f"    Steers around {_dist(h.detour_length_m)} of street near "
                f"here, peaking at {h.peak_risk:.2f} "
                f"({risk_band(h.peak_risk)}) on the direct route."
            )

    # --- honesty ----------------------------------------------------------
    caveats: List[str] = []
    if remaining:
        worst_len = sum(L_ for _, _, L_ in remaining)
        caveats.append(
            f"The recommended route still passes through {_dist(worst_len)} of "
            f"{risk_band(remaining[0][1])}-risk street (peak "
            f"{remaining[0][1]:.2f}). This is the safest available path, not a "
            f"safe one in absolute terms."
        )
    caveats.append(_unobserved_share_sentence(unobs_len, unobs_frac, hon))
    fs = hon.field_status
    if fs and fs.get("stale"):
        caveats.insert(0, (
            f"Risk map is STALE: last updated at "
            f"{_iso_short(fs.get('as_of_iso'))}"
            + (f" ({_dur(fs['age_s'])} ago)" if fs.get("age_s") is not None else "")
            + f" — {'; '.join(fs.get('reasons') or ['live updates failed'])}. "
            f"This route was computed on that last consistent map."
        ))
    lines.append("")
    lines.append("Worth knowing:")
    for c in caveats:
        lines.append(f"  • {c}")
    lines.extend(_stretch_lines(hon))
    if fs and not fs.get("stale") and fs.get("as_of_iso"):
        lines.append("")
        lines.append(
            f"Map: live ({fs.get('engine', 'legacy')} engine), last updated "
            f"{_iso_short(fs['as_of_iso'])}, version {fs.get('version')}."
        )

    return "\n".join(lines)


def _unobserved_share_sentence(unobs_len: float, unobs_frac: float, h: _Honesty) -> str:
    """Always present, including 0%: the route report must state it."""
    if unobs_frac <= 0.0:
        return ("Unobserved share: 0% — every stretch of this route is "
                "within camera coverage.")
    head = (f"Unobserved share: {unobs_frac:.0%} of this route "
            f"({_dist(unobs_len)}) has no camera coverage.")
    if h.network_field:
        rng = (f" (background interval {h.background[0]:.2f}–{h.background[1]:.2f})"
               if h.background else "")
        return head + (f" Risk there is UNKNOWN, shown as a wide interval{rng} — "
                       f"not a measured value.")
    prior = f" ({h.prior:.2f})" if h.prior is not None else ""
    return head + (f" Those stretches are scored with a fixed placeholder "
                   f"prior{prior}, not with evidence — treat them as unknown "
                   f"rather than safe.")


def _stretch_lines(h: _Honesty, min_len: float = 50.0, max_items: int = 6) -> List[str]:
    """One line per unobserved stretch worth naming (network field only)."""
    if not h.stretches:
        return []
    named = [s for s in h.stretches if s["length_m"] >= min_len]
    rest = [s for s in h.stretches if s["length_m"] < min_len]
    out = ["", "Where the route has no camera coverage:"]
    for s in named[:max_items]:
        out.append(
            f"  – {_dist(s['start_m'])}–{_dist(s['end_m'])} along the route "
            f"({_dist(s['length_m'])}): no camera coverage — risk is UNKNOWN, "
            f"shown as wide interval {s['q10']:.2f}–{s['q90']:.2f}."
        )
    hidden = named[max_items:] + rest
    if hidden:
        out.append(f"  – plus {len(hidden)} shorter or further unobserved "
                   f"stretch{'es' if len(hidden) != 1 else ''} totalling "
                   f"{_dist(sum(s['length_m'] for s in hidden))}.")
    return out


def _iso_short(iso: Optional[str]) -> str:
    if not iso:
        return "an unknown time"
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def _narrate_uncertainty(u: Dict[str, dict], recommended: Route) -> str:
    """Gap N2/N3/N4: say how sure we are, how fresh the evidence is, and
    how much of the route rests on the unobserved-area prior."""
    rec, sho = u["recommended"], u["shortest"]
    lines = ["", "How certain this is:"]
    lines.append(
        f"  • Expected risk exposure {rec['mean']:.0f} risk-metres, plausible "
        f"range {rec['q10']:.0f}-{rec['q90']:.0f} (10th-90th percentile over "
        f"joint scenarios); worst-{1 - rec['cvar_beta']:.0%} average "
        f"(CVaR) {rec['cvar']:.0f}. Shortest route: {sho['mean']:.0f} "
        f"({sho['q10']:.0f}-{sho['q90']:.0f})."
    )
    same = abs(rec["mean"] - sho["mean"]) < 1e-9
    if not same and rec["q10"] <= sho["q90"] and sho["q10"] <= rec["q90"]:
        lines.append(
            "  • The two ranges overlap, so the safety advantage is not certain "
            "under the model's own uncertainty."
        )
    age = rec.get("newest_evidence_age_days")
    old = rec.get("oldest_evidence_age_days")
    if age is None:
        lines.append("  • No camera evidence lies along this route.")
    else:
        lines.append(
            f"  • The newest camera evidence along the route is from "
            f"{_ago(age)}, the oldest from {_ago(old)}. Older evidence is "
            f"treated as less certain, not as safer."
        )
    # The unobserved share is stated once, under "Worth knowing".
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _dist(metres: float) -> str:
    if metres < 1000:
        return f"{metres:.0f} m"
    return f"{metres / 1000:.2f} km"


def _dur(seconds: float) -> str:
    minutes = seconds / 60.0
    if minutes < 1:
        return f"{seconds:.0f} s"
    if minutes < 60:
        return f"{minutes:.0f} min"
    return f"{minutes / 60:.1f} h"


def _ago(age_days: float) -> str:
    """Human phrasing for recency. Precision matters most for recent events."""
    hours = age_days * 24.0
    if hours < 1:
        return f"{hours * 60:.0f} minutes ago"
    if hours < 24:
        return f"{hours:.0f} hours ago"
    if age_days < 2:
        return "yesterday"
    if age_days < 14:
        return f"{age_days:.0f} days ago"
    if age_days < 60:
        return f"{age_days / 7:.0f} weeks ago"
    return f"{age_days / 30:.0f} months ago"
