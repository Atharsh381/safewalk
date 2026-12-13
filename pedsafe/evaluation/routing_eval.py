"""
Does the recommended route actually make people safer, and what does it cost?

This is the evaluation that speaks directly to the problem statement. One
route proves nothing -- the map might happen to have a convenient detour
between those two points. The question is what the system does ACROSS MANY
journeys, and whether the answer holds up when you look at the distribution
rather than the average.

WHAT IS MEASURED
----------------
For each of N source/destination pairs, route twice -- distance-only and
risk-aware -- and record:

    distance overhead %   how much further the safer route is
    exposure reduction %  how much risk-exposure (risk x metres) it removes
    peak risk reduction %  how much the single worst stretch improves
    efficiency            exposure reduction per 1% of extra distance

REPORT THE DISTRIBUTION, NOT JUST THE MEAN
------------------------------------------
"On average the recommended route reduced risk by 34%" hides the two things a
reader should want to know: how often the system finds no improvement at all,
and whether the average is carried by a handful of dramatic cases. So the
report includes the median, the quartiles, and explicitly counts the pairs
where the recommendation was simply the shortest path because nothing better
existed. A system that helps on 40% of journeys and does nothing on 60% is a
useful system, but it must be described as that and not as a 34% average.

PAIRS ARE SAMPLED WITH A MINIMUM SEPARATION
-------------------------------------------
Two adjacent intersections have exactly one sensible route, so including such
pairs pads the sample with cases where no routing decision exists, dragging
every average toward zero and making the system look worse than it is. Only
journeys long enough to have alternatives are sampled, and the threshold is
reported so the reader can judge it.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import RoutingConfig
from ..network.graph import RoadNetwork
from ..risk.scoring import RiskField
from ..routing.dijkstra import (
    Route,
    RouteComparison,
    alpha_sweep,
    dijkstra,
    pareto_filter,
    shortest_path,
)
from ..routing.recommender import recommend


@dataclass
class PairResult:
    source: str
    target: str
    shortest_m: float
    recommended_m: float
    shortest_exposure: float
    recommended_exposure: float
    shortest_mean_risk: float
    recommended_mean_risk: float
    shortest_peak: float
    recommended_peak: float
    distance_overhead_pct: float
    exposure_reduction_pct: float
    peak_reduction_pct: float
    efficiency: float
    improved: bool
    alpha: float

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        for k, v in d.items():
            if isinstance(v, float) and math.isinf(v):
                d[k] = None
        return d


@dataclass
class RoutingEvaluation:
    pairs: List[PairResult]
    strategy: str
    min_separation_m: float
    n_requested: int
    n_failed: int = 0

    # -- aggregates --------------------------------------------------------

    @property
    def improved(self) -> List[PairResult]:
        return [p for p in self.pairs if p.improved]

    def _stats(self, values: Sequence[float]) -> Dict[str, float]:
        vals = sorted(v for v in values if not math.isinf(v) and not math.isnan(v))
        if not vals:
            return {"n": 0}
        n = len(vals)

        def q(p: float) -> float:
            return vals[min(n - 1, max(0, int(round(p * (n - 1)))))]

        return {
            "n": n,
            "mean": sum(vals) / n,
            "p25": q(0.25),
            "median": q(0.50),
            "p75": q(0.75),
            "min": vals[0],
            "max": vals[-1],
        }

    def summary(self) -> Dict:
        imp = self.improved
        return {
            "strategy": self.strategy,
            "n_pairs_evaluated": len(self.pairs),
            "n_pairs_failed": self.n_failed,
            "min_separation_m": self.min_separation_m,
            "n_pairs_improved": len(imp),
            "improvement_rate": len(imp) / max(len(self.pairs), 1),
            # Over ALL pairs, including those with no improvement. This is the
            # number that describes the deployed system's real behaviour.
            "all_pairs": {
                "distance_overhead_pct":
                    self._stats([p.distance_overhead_pct for p in self.pairs]),
                "exposure_reduction_pct":
                    self._stats([p.exposure_reduction_pct for p in self.pairs]),
                "peak_reduction_pct":
                    self._stats([p.peak_reduction_pct for p in self.pairs]),
            },
            # Restricted to pairs where a safer route existed. This is the
            # number that describes the quality of the trade WHEN one is
            # available. Both are reported; quoting only this one would
            # overstate the system.
            "improved_pairs_only": {
                "distance_overhead_pct":
                    self._stats([p.distance_overhead_pct for p in imp]),
                "exposure_reduction_pct":
                    self._stats([p.exposure_reduction_pct for p in imp]),
                "peak_reduction_pct":
                    self._stats([p.peak_reduction_pct for p in imp]),
                "efficiency": self._stats([p.efficiency for p in imp]),
            },
        }

    def report(self) -> str:
        s = self.summary()
        lines = [
            "ROUTING EFFECTIVENESS",
            "=" * 42,
            f"  {s['n_pairs_evaluated']} journeys evaluated "
            f"(strategy: {s['strategy']}, minimum separation "
            f"{s['min_separation_m']:.0f} m)",
            f"  a safer route existed for {s['n_pairs_improved']} of them "
            f"({s['improvement_rate']:.0%})",
            "",
            "  Across ALL journeys:",
        ]
        for key, label in [
            ("exposure_reduction_pct", "risk exposure removed"),
            ("distance_overhead_pct", "extra distance"),
            ("peak_reduction_pct", "worst-stretch improvement"),
        ]:
            st = s["all_pairs"][key]
            if st.get("n"):
                lines.append(
                    f"    {label:<26} median {st['median']:>6.1f}%   "
                    f"mean {st['mean']:>6.1f}%   "
                    f"IQR {st['p25']:.1f}–{st['p75']:.1f}%"
                )
        lines += ["", "  Restricted to journeys where a safer route existed:"]
        for key, label in [
            ("exposure_reduction_pct", "risk exposure removed"),
            ("distance_overhead_pct", "extra distance"),
            ("efficiency", "risk removed per 1% detour"),
        ]:
            st = s["improved_pairs_only"][key]
            if st.get("n"):
                unit = "" if key == "efficiency" else "%"
                lines.append(
                    f"    {label:<26} median {st['median']:>6.1f}{unit}   "
                    f"mean {st['mean']:>6.1f}{unit}"
                )
        if s["n_pairs_failed"]:
            lines.append(f"\n  {s['n_pairs_failed']} pairs failed to route")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "pairs": [p.to_dict() for p in self.pairs]}


def sample_pairs(
    network: RoadNetwork,
    n: int,
    min_separation_m: float = 800.0,
    seed: int = 3,
) -> List[Tuple[str, str]]:
    """Random origin/destination pairs at least `min_separation_m` apart."""
    rng = random.Random(seed)
    node_ids = sorted(network.nodes)
    pairs: List[Tuple[str, str]] = []
    seen: set = set()
    attempts = 0
    max_attempts = n * 400

    while len(pairs) < n and attempts < max_attempts:
        attempts += 1
        a, b = rng.choice(node_ids), rng.choice(node_ids)
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        na, nb = network.nodes[a], network.nodes[b]
        if math.hypot(na.x - nb.x, na.y - nb.y) < min_separation_m:
            continue
        seen.add(key)
        pairs.append((a, b))
    return pairs


def evaluate_routing(
    network: RoadNetwork,
    risk_field: RiskField,
    n_pairs: int = 60,
    cfg: Optional[RoutingConfig] = None,
    strategy: str = "knee",
    min_separation_m: float = 800.0,
    max_detour_pct: float = 30.0,
    seed: int = 3,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
) -> RoutingEvaluation:
    """Route many journeys and summarise the safety/distance trade-off."""
    cfg = cfg or RoutingConfig()
    od_pairs = list(pairs) if pairs else sample_pairs(
        network, n_pairs, min_separation_m, seed
    )

    results: List[PairResult] = []
    failed = 0
    for src, dst in od_pairs:
        try:
            rec = recommend(
                network, risk_field, src, dst, cfg,
                strategy=strategy, max_detour_pct=max_detour_pct,
            )
        except ValueError:
            failed += 1
            continue

        c = rec.comparison
        results.append(
            PairResult(
                source=src, target=dst,
                shortest_m=rec.shortest.length_m,
                recommended_m=rec.route.length_m,
                shortest_exposure=rec.shortest.exposure,
                recommended_exposure=rec.route.exposure,
                shortest_mean_risk=rec.shortest.mean_risk,
                recommended_mean_risk=rec.route.mean_risk,
                shortest_peak=rec.shortest.max_edge_risk,
                recommended_peak=rec.route.max_edge_risk,
                distance_overhead_pct=c.distance_overhead_pct,
                exposure_reduction_pct=c.exposure_reduction_pct,
                peak_reduction_pct=c.peak_risk_reduction_pct,
                efficiency=c.efficiency,
                improved=not c.is_same_route,
                alpha=rec.route.alpha,
            )
        )

    return RoutingEvaluation(
        pairs=results, strategy=strategy, min_separation_m=min_separation_m,
        n_requested=len(od_pairs), n_failed=failed,
    )


def alpha_response_curve(
    network: RoadNetwork,
    risk_field: RiskField,
    n_pairs: int = 30,
    alphas: Sequence[float] = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95),
    min_separation_m: float = 800.0,
    seed: int = 3,
) -> List[Dict]:
    """Average trade-off at each alpha — the curve for the report.

    Shows the reader the whole design space rather than the single operating
    point that was chosen, and makes the choice of alpha (or of the knee rule)
    inspectable rather than asserted.
    """
    od_pairs = sample_pairs(network, n_pairs, min_separation_m, seed)
    rows: List[Dict] = []

    for a in alphas:
        overheads, reductions, peaks, changed = [], [], [], 0
        for src, dst in od_pairs:
            base = shortest_path(network, src, dst, risk_field=risk_field)
            cand = dijkstra(network, risk_field, src, dst, alpha=a)
            if base is None or cand is None:
                continue
            cmp_ = RouteComparison(shortest=base, candidate=cand)
            overheads.append(cmp_.distance_overhead_pct)
            reductions.append(cmp_.exposure_reduction_pct)
            peaks.append(cmp_.peak_risk_reduction_pct)
            if not cmp_.is_same_route:
                changed += 1
        n = max(len(overheads), 1)
        rows.append(
            {
                "alpha": a,
                "lambda": a / (1 - a) if a < 1 else float("inf"),
                "mean_distance_overhead_pct": sum(overheads) / n,
                "mean_exposure_reduction_pct": sum(reductions) / n,
                "mean_peak_reduction_pct": sum(peaks) / n,
                "pct_routes_changed": changed / n * 100.0,
                "n_pairs": len(overheads),
            }
        )
    return rows


def save_evaluation(path: str | Path, result: RoutingEvaluation) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result.to_dict(), indent=2))
    return p


def save_csv(path: str | Path, result: RoutingEvaluation) -> Path:
    """Per-journey results as CSV, for a table in the report."""
    import csv

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.to_dict() for r in result.pairs]
    if not rows:
        p.write_text("")
        return p
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p
