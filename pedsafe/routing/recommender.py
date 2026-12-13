"""
The recommender: choose ONE route to put in front of the user, and justify it.

Everything upstream produces options. This module makes the decision, which
is a different and harder job -- the trade-off between distance and safety has
no objectively correct answer, so the honest thing is to be explicit about
which rule was applied and why.

Three strategies, in increasing order of how much they respect the user:

  "alpha"          Fixed preference. You state alpha, you get the optimum for
                   that alpha. Deterministic and simple, but alpha is an
                   abstract number nobody has an intuition for.

  "knee"           Let the data choose. Sweep alpha, build the Pareto
                   frontier, and take the corner where extra walking stops
                   buying meaningful safety. No magic constant. This is the
                   default.

  "detour_budget"  Let the user state the constraint in their own terms:
                   "safest route that is at most 25% longer". The most
                   honest interface of the three, because the promise it
                   makes is one the user can check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..config import Config, RoutingConfig
from ..network.graph import RoadNetwork
from ..risk.scoring import RiskField
from .dijkstra import (
    Route,
    RouteComparison,
    alpha_sweep,
    dijkstra,
    find_knee,
    pareto_filter,
    safest_within_detour,
    shortest_path,
)
from .explain import RouteExplanation, explain


@dataclass
class Recommendation:
    """The complete answer to 'how should I walk from A to B?'"""

    explanation: RouteExplanation
    frontier: List[Route]
    strategy: str

    @property
    def route(self) -> Route:
        return self.explanation.recommended

    @property
    def shortest(self) -> Route:
        return self.explanation.shortest

    @property
    def comparison(self) -> RouteComparison:
        return self.explanation.comparison

    @property
    def narrative(self) -> str:
        return self.explanation.narrative

    def to_dict(self) -> dict:
        d = self.explanation.to_dict()
        d["strategy"] = self.strategy
        d["frontier"] = [r.to_dict() for r in self.frontier]
        return d

    def print_report(self) -> None:
        print("=" * 74)
        print(f"ROUTE RECOMMENDATION   {self.route.source}  ->  {self.route.target}")
        print("=" * 74)
        print(self.narrative)
        if len(self.frontier) > 1:
            print()
            print("Trade-off frontier (all non-dominated options):")
            print(
                f"  {'alpha':>6} {'length':>10} {'mean risk':>10} "
                f"{'peak':>7} {'exposure':>10}   note"
            )
            for r in self.frontier:
                note = ""
                if r.signature == self.route.signature:
                    note = "<- recommended"
                elif r.signature == self.shortest.signature:
                    note = "shortest"
                print(
                    f"  {r.alpha:>6.2f} {r.length_m:>9.0f}m {r.mean_risk:>10.3f} "
                    f"{r.max_edge_risk:>7.3f} {r.exposure:>10.0f}   {note}"
                )
        print("=" * 74)


def recommend(
    network: RoadNetwork,
    risk_field: RiskField,
    source: str,
    target: str,
    cfg: Optional[RoutingConfig] = None,
    strategy: str = "knee",
    max_detour_pct: float = 30.0,
    now: Optional[float] = None,
    field_status: Optional[dict] = None,
) -> Recommendation:
    """Produce the recommended route, its alternatives, and the explanation.

    Raises
    ------
    ValueError
        If source and target are in different components of the graph, or the
        `max_edge_risk` constraint makes the target unreachable. Both are real
        failures the caller must handle -- returning a silently degraded route
        would be worse than an error.
    """
    cfg = cfg or RoutingConfig()

    # The distance-only baseline. Computed with the risk field attached so it
    # is *annotated* with the risk it passes through -- but alpha=0 means that
    # risk does not influence which path is chosen. This is the control group.
    base = shortest_path(network, source, target, risk_field=risk_field)
    if base is None:
        raise ValueError(
            f"No path exists between {source} and {target}. "
            "They are in different components of the network."
        )

    frontier_raw = alpha_sweep(
        network, risk_field, source, target,
        alphas=cfg.alpha_sweep, max_edge_risk=cfg.max_edge_risk,
    )
    if not frontier_raw:
        raise ValueError(
            f"No route from {source} to {target} satisfies max_edge_risk="
            f"{cfg.max_edge_risk}. Relax the constraint or accept the risk."
        )
    frontier = pareto_filter(frontier_raw)

    # -- pick one ----------------------------------------------------------
    if strategy == "alpha":
        chosen = dijkstra(
            network, risk_field, source, target,
            alpha=cfg.alpha, max_edge_risk=cfg.max_edge_risk,
        )
        if chosen is None:
            raise ValueError("max_edge_risk makes the target unreachable")
    elif strategy == "knee":
        chosen = find_knee(frontier) or base
    elif strategy == "detour_budget":
        chosen = safest_within_detour(frontier, base, max_detour_pct) or base
    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            "Expected 'alpha', 'knee' or 'detour_budget'."
        )

    # A recommendation that is longer AND riskier than the baseline is never
    # right. This can only happen with an aggressive max_edge_risk constraint,
    # but if it does we say so rather than shipping a worse route.
    if (
        chosen.signature != base.signature
        and chosen.length_m >= base.length_m
        and chosen.exposure >= base.exposure
    ):
        chosen = base

    exp = explain(
        network=network,
        risk_field=risk_field,
        recommended=chosen,
        shortest=base,
        alternatives=[r for r in frontier if r.signature != chosen.signature],
        now=now,
        speed_mps=cfg.walking_speed_mps,
        field_status=field_status,
    )
    return Recommendation(explanation=exp, frontier=frontier, strategy=strategy)


def recommend_between_points(
    network: RoadNetwork,
    risk_field: RiskField,
    src_xy: tuple,
    dst_xy: tuple,
    **kwargs,
) -> Recommendation:
    """Same, but from arbitrary map coordinates, snapped to intersections.

    Real users give you a doorway, not a graph node. Snapping is the standard
    approach and is exactly what a real routing engine does at the first and
    last metres of a journey.
    """
    src = network.nearest_node(*src_xy)
    dst = network.nearest_node(*dst_xy)
    return recommend(network, risk_field, src, dst, **kwargs)
