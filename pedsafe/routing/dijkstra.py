"""
Risk-aware shortest path.

--------------------------------------------------------------------------
THE COST FUNCTION, AND WHY IT IS NOT A WEIGHTED AVERAGE
--------------------------------------------------------------------------
The obvious way to trade safety against distance is a weighted sum of
normalised quantities:

    cost(e) = alpha * (risk(e) / risk_max) + (1 - alpha) * (len(e) / len_max)

This is what most student projects do, and it is subtly broken. The risk term
is charged *per edge*, not per metre. So a 400 m street counts its risk once,
while the same 400 m split into four 100 m segments counts it four times.
Adding a node in the middle of a street -- which changes nothing about the
real world -- changes the recommended route. A cost function whose answer
depends on how finely you happened to draw the map is not measuring anything.

The fix is to make cost *length-additive*: every metre pays, and risk sets the
price per metre.

    cost(e) = length(e) * (1 + lambda * risk(e))          with risk in [0, 1]

Read it as: walking one metre through a place of risk r feels like walking
(1 + lambda * r) metres. This is subdivision-invariant, it stays in metres so
it is physically interpretable, and it degrades gracefully -- lambda = 0 gives
back the ordinary shortest path exactly.

--------------------------------------------------------------------------
THE alpha KNOB
--------------------------------------------------------------------------
lambda lives in [0, inf), which is awkward to expose to a user. So the public
parameter is alpha in [0, 1), with

    lambda = alpha / (1 - alpha)

    alpha = 0.00  ->  lambda = 0.00  ->  pure shortest path, risk ignored
    alpha = 0.33  ->  lambda = 0.50  ->  worst streets feel 1.5x their length
    alpha = 0.50  ->  lambda = 1.00  ->  worst streets feel 2x their length
    alpha = 0.75  ->  lambda = 3.00  ->  worst streets feel 4x their length
    alpha -> 1.00 ->  lambda -> inf  ->  minimise risk almost regardless of distance

This substitution is not arbitrary. Expanding the cost:

    cost(e) = len(e) * (1 + [alpha/(1-alpha)] * risk(e))
            = [1/(1-alpha)] * [ (1-alpha)*len(e) + alpha*risk(e)*len(e) ]

The bracket is exactly a convex combination of distance and risk-exposure, and
the leading factor is a positive constant that is identical for every edge --
so it cannot change which path is cheapest. In other words, alpha really is
the familiar "weight between the two objectives", and the multiplicative form
is that same trade-off written so it cannot be broken by subdivision.

--------------------------------------------------------------------------
WHY DIJKSTRA IS VALID HERE
--------------------------------------------------------------------------
Dijkstra requires non-negative edge weights. Here length > 0, risk >= 0 and
lambda >= 0, so every weight is strictly positive. The algorithm is therefore
exact -- this is the true optimum of the stated objective, not a heuristic.

It is implemented from scratch below rather than imported, because "develop a
risk-aware pedestrian routing algorithm" is the objective, and because the
relaxation step is the one place where the risk model actually touches the
routing decision. That line should be visible.

Complexity: O(E log V) with a binary heap.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import RoutingConfig
from ..network.graph import RoadNetwork
from ..risk.scoring import RiskField

INF = float("inf")


def lambda_from_alpha(alpha: float) -> float:
    """alpha in [0, 1) -> lambda in [0, inf). See the module docstring."""
    if not 0.0 <= alpha < 1.0:
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    return alpha / (1.0 - alpha)


def edge_cost(length_m: float, risk: float, lam: float) -> float:
    """The one line that defines what 'a good route' means in this system."""
    return length_m * (1.0 + lam * risk)


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@dataclass
class Route:
    """A path plus every number needed to judge and explain it."""

    nodes: List[str]
    edge_indices: List[int]
    edge_risks: List[float]
    edge_lengths: List[float]
    alpha: float
    cost: float
    source: str
    target: str
    #: Risk-aversion weight used for the cost (gap N4). 0 = expected risk.
    kappa_sigma: float = 0.0

    # -- physical quantities ------------------------------------------------

    @property
    def length_m(self) -> float:
        return sum(self.edge_lengths)

    @property
    def n_segments(self) -> int:
        return len(self.edge_indices)

    def eta_seconds(self, speed_mps: float = 1.35) -> float:
        return self.length_m / max(speed_mps, 1e-6)

    # -- risk quantities ----------------------------------------------------

    @property
    def exposure(self) -> float:
        """Risk-metres: the integral of risk along the path.

        This, not the mean, is the quantity the router actually minimises as
        alpha -> 1, and it is the honest measure of total danger encountered:
        200 m at risk 0.8 is worse than 100 m at risk 0.8, and exposure says
        so while a mean would call them identical.
        """
        return sum(r * L for r, L in zip(self.edge_risks, self.edge_lengths))

    @property
    def mean_risk(self) -> float:
        """Length-weighted average risk -- the risk of a typical metre walked.

        Length-weighted, not a plain mean over segments: a 20 m alley and a
        400 m boulevard are not equal contributors to what you experience.
        """
        L = self.length_m
        return self.exposure / L if L > 0 else 0.0

    @property
    def max_edge_risk(self) -> float:
        """The worst moment on the route.

        Averages hide bottlenecks. A route can have a comfortable mean risk
        and still route you through one genuinely dangerous 80 m stretch, and
        that stretch is what a pedestrian will actually remember.
        """
        return max(self.edge_risks) if self.edge_risks else 0.0

    def risk_above(self, threshold: float) -> float:
        """Metres walked through risk above `threshold`."""
        return sum(
            L for r, L in zip(self.edge_risks, self.edge_lengths) if r > threshold
        )

    # -- identity -----------------------------------------------------------

    @property
    def signature(self) -> Tuple[str, ...]:
        """Identity of the path itself, for deduplicating a sweep."""
        return tuple(self.nodes)

    def edge_key_set(self) -> set:
        return set(self.edge_indices)

    def to_dict(self, speed_mps: float = 1.35) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "alpha": self.alpha,
            "kappa_sigma": self.kappa_sigma,
            "nodes": self.nodes,
            "edge_indices": self.edge_indices,
            "length_m": round(self.length_m, 2),
            "eta_min": round(self.eta_seconds(speed_mps) / 60.0, 1),
            "exposure_risk_m": round(self.exposure, 2),
            "mean_risk": round(self.mean_risk, 4),
            "max_edge_risk": round(self.max_edge_risk, 4),
            "n_segments": self.n_segments,
            "cost": round(self.cost, 2),
        }

    def __repr__(self) -> str:
        return (
            f"Route({self.source}->{self.target}, alpha={self.alpha:.2f}, "
            f"{self.length_m:.0f} m, mean_risk={self.mean_risk:.3f}, "
            f"max_risk={self.max_edge_risk:.3f}, {self.n_segments} segments)"
        )


# ---------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------


def dijkstra(
    network: RoadNetwork,
    risk_field: Optional[RiskField],
    source: str,
    target: str,
    alpha: float = 0.5,
    max_edge_risk: Optional[float] = None,
    kappa_sigma: float = 0.0,
    banned_edges: Optional[set] = None,
    banned_nodes: Optional[set] = None,
) -> Optional[Route]:
    """Cheapest path from `source` to `target` under the risk-aware cost.

    Gap N4 (risk-averse routing): with `kappa_sigma` > 0 and a field that
    exposes `edge_std` (risk.network_field.NetworkRiskField), the risk term
    becomes mu + kappa_sigma * sigma. The cost stays length-additive and
    non-negative, so Dijkstra remains exact and subdivision-invariant.
    Route.edge_risks still reports the MEAN risk, so exposure numbers stay
    comparable across kappa values. `banned_edges` / `banned_nodes` support
    Yen's k-shortest paths.

    Parameters
    ----------
    risk_field
        If None, every edge has risk 0 and this reduces to a plain shortest
        path. Useful for computing the distance-only baseline.
    alpha
        Risk/distance trade-off in [0, 1). See the module docstring.
    max_edge_risk
        Hard constraint: never traverse a segment riskier than this. Expresses
        "not down that alley at any price", which no soft weighting can. May
        make the target unreachable, in which case None is returned -- the
        caller decides whether to relax it rather than the algorithm silently
        doing so.

    Returns
    -------
    Route, or None if no admissible path exists.
    """
    if source not in network.nodes:
        raise KeyError(f"Unknown source node: {source}")
    if target not in network.nodes:
        raise KeyError(f"Unknown target node: {target}")

    lam = lambda_from_alpha(alpha)

    if source == target:
        return Route(
            nodes=[source], edge_indices=[], edge_risks=[], edge_lengths=[],
            alpha=alpha, cost=0.0, source=source, target=target,
        )

    def risk_of(edge_index: int) -> float:
        return 0.0 if risk_field is None else risk_field.edge_risk(edge_index)

    cost_risk_of = _cost_risk_fn(risk_field, kappa_sigma)
    banned_edges = banned_edges or set()
    banned_nodes = banned_nodes or set()
    if source in banned_nodes:
        return None

    dist: Dict[str, float] = {source: 0.0}
    prev: Dict[str, Tuple[str, int]] = {}
    settled: set = set()

    # (cost_so_far, node). Ties broken by node id so runs are reproducible.
    heap: List[Tuple[float, str]] = [(0.0, source)]

    while heap:
        d, node = heapq.heappop(heap)
        if node in settled:
            continue  # a stale heap entry, superseded by a cheaper one
        settled.add(node)

        if node == target:
            break  # Dijkstra settles nodes in cost order: this is optimal

        for nbr, edge_index in network.neighbours(node):
            if nbr in settled or nbr in banned_nodes or edge_index in banned_edges:
                continue
            r = risk_of(edge_index)

            # --- the hard constraint --------------------------------------
            if max_edge_risk is not None and r > max_edge_risk:
                continue

            # --- the relaxation step: this is the whole algorithm ---------
            w = edge_cost(network.edges[edge_index].length_m,
                          cost_risk_of(edge_index), lam)
            nd = d + w
            if nd < dist.get(nbr, INF) - 1e-12:
                dist[nbr] = nd
                prev[nbr] = (node, edge_index)
                heapq.heappush(heap, (nd, nbr))

    if target not in dist:
        return None  # unreachable, usually because max_edge_risk cut the graph

    # --- reconstruct ------------------------------------------------------
    nodes: List[str] = [target]
    edge_indices: List[int] = []
    cur = target
    while cur != source:
        parent, edge_index = prev[cur]
        edge_indices.append(edge_index)
        nodes.append(parent)
        cur = parent
    nodes.reverse()
    edge_indices.reverse()

    return Route(
        nodes=nodes,
        edge_indices=edge_indices,
        edge_risks=[risk_of(i) for i in edge_indices],
        edge_lengths=[network.edges[i].length_m for i in edge_indices],
        alpha=alpha,
        cost=dist[target],
        source=source,
        target=target,
        kappa_sigma=kappa_sigma,
    )


def _cost_risk_fn(risk_field, kappa_sigma: float):
    """Risk term used in the COST: mean, or mean + kappa * std (N4)."""
    if risk_field is None:
        return lambda i: 0.0
    if kappa_sigma < 0:
        raise ValueError("kappa_sigma must be >= 0")
    if kappa_sigma > 0:
        if not hasattr(risk_field, "edge_cost_risk"):
            raise TypeError(
                "kappa_sigma > 0 needs a field with uncertainty "
                "(risk.network_field.NetworkRiskField)"
            )
        return lambda i: risk_field.edge_cost_risk(i, kappa_sigma)
    return risk_field.edge_risk


def shortest_path(
    network: RoadNetwork, source: str, target: str,
    risk_field: Optional[RiskField] = None,
) -> Optional[Route]:
    """The distance-only baseline (alpha = 0).

    `risk_field` is optional and does not affect the path chosen -- it is used
    only to annotate the baseline with the risk it happens to pass through, so
    the comparison against the safe route is like for like.
    """
    return dijkstra(network, risk_field, source, target, alpha=0.0)


# ---------------------------------------------------------------------------
# Trade-off analysis
# ---------------------------------------------------------------------------


@dataclass
class RouteComparison:
    """A safe route measured against the shortest route."""

    shortest: Route
    candidate: Route

    @property
    def distance_overhead_pct(self) -> float:
        base = self.shortest.length_m
        if base <= 0:
            return 0.0
        return (self.candidate.length_m - base) / base * 100.0

    @property
    def exposure_reduction_pct(self) -> float:
        """Reduction in total risk-metres. The headline safety number."""
        base = self.shortest.exposure
        if base <= 1e-12:
            return 0.0
        return (base - self.candidate.exposure) / base * 100.0

    @property
    def mean_risk_reduction_pct(self) -> float:
        base = self.shortest.mean_risk
        if base <= 1e-12:
            return 0.0
        return (base - self.candidate.mean_risk) / base * 100.0

    @property
    def peak_risk_reduction_pct(self) -> float:
        base = self.shortest.max_edge_risk
        if base <= 1e-12:
            return 0.0
        return (base - self.candidate.max_edge_risk) / base * 100.0

    @property
    def extra_metres(self) -> float:
        return self.candidate.length_m - self.shortest.length_m

    def extra_seconds(self, speed_mps: float = 1.35) -> float:
        return self.extra_metres / max(speed_mps, 1e-6)

    @property
    def is_same_route(self) -> bool:
        return self.candidate.signature == self.shortest.signature

    @property
    def efficiency(self) -> float:
        """Risk reduction bought per 1% of extra walking.

        The single most useful summary of whether a detour is worth it. An
        efficiency of 5 means each 1% of extra distance removed 5% of the
        risk exposure -- an excellent trade. Below ~1 the detour is
        questionable.
        """
        oh = self.distance_overhead_pct
        if oh <= 1e-6:
            return INF if self.exposure_reduction_pct > 0 else 0.0
        return self.exposure_reduction_pct / oh

    def to_dict(self) -> dict:
        eff = self.efficiency
        return {
            "distance_overhead_pct": round(self.distance_overhead_pct, 2),
            "exposure_reduction_pct": round(self.exposure_reduction_pct, 2),
            "mean_risk_reduction_pct": round(self.mean_risk_reduction_pct, 2),
            "peak_risk_reduction_pct": round(self.peak_risk_reduction_pct, 2),
            "extra_metres": round(self.extra_metres, 1),
            "extra_minutes": round(self.extra_seconds() / 60.0, 1),
            "efficiency": None if math.isinf(eff) else round(eff, 2),
            "same_as_shortest": self.is_same_route,
        }


def alpha_sweep(
    network: RoadNetwork,
    risk_field: RiskField,
    source: str,
    target: str,
    alphas: Sequence[float] = RoutingConfig().alpha_sweep,
    max_edge_risk: Optional[float] = None,
) -> List[Route]:
    """Route at several alphas and keep the distinct paths, shortest first.

    Sweeping alpha traces the Pareto frontier of the two objectives. Because
    many alphas produce the same path, the result is usually a handful of
    genuinely different options -- which is exactly what you want to show a
    user, and exactly the plot a report needs.
    """
    seen: Dict[Tuple[str, ...], Route] = {}
    for a in alphas:
        r = dijkstra(network, risk_field, source, target, alpha=a,
                     max_edge_risk=max_edge_risk)
        if r is None:
            continue
        # Keep the lowest alpha that produces each distinct path: it is the
        # weakest preference that already gets you this route.
        if r.signature not in seen:
            seen[r.signature] = r
    routes = list(seen.values())
    routes.sort(key=lambda r: r.length_m)
    return routes


def pareto_filter(routes: Sequence[Route]) -> List[Route]:
    """Drop dominated routes: longer AND more exposed than another option.

    A route that is both longer and riskier than an alternative is never the
    right answer for anyone, whatever their preference. Removing them leaves
    only real choices.
    """
    keep: List[Route] = []
    for r in routes:
        dominated = any(
            (o.length_m <= r.length_m + 1e-9)
            and (o.exposure <= r.exposure + 1e-9)
            and (o.length_m < r.length_m - 1e-9 or o.exposure < r.exposure - 1e-9)
            for o in routes
        )
        if not dominated:
            keep.append(r)
    keep.sort(key=lambda r: r.length_m)
    return keep


def find_knee(routes: Sequence[Route]) -> Optional[Route]:
    """Pick the best-value route on the frontier, with no alpha to guess.

    Plot the Pareto routes as (extra distance, risk removed). The frontier
    typically rises steeply -- a small detour buys a large safety gain -- and
    then flattens, where each further metre buys almost nothing. The corner
    between those regimes is the natural recommendation.

    We find it with the standard chord method: draw the straight line from the
    first frontier point to the last, and take the point lying furthest from
    that line. It needs no tuning parameter, which is the point -- it replaces
    one arbitrary constant (alpha) with a property of the data.
    """
    pts = [(r.length_m, r.exposure) for r in routes]
    if len(pts) < 3:
        return routes[0] if routes else None

    x0, y0 = pts[0]
    x1, y1 = pts[-1]
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return routes[0]

    best_i, best_d = 0, -1.0
    for i, (x, y) in enumerate(pts):
        # Perpendicular distance from point to the chord.
        d = abs(dy * (x - x0) - dx * (y - y0)) / norm
        if d > best_d:
            best_i, best_d = i, d
    return routes[best_i]


def safest_within_detour(
    routes: Sequence[Route], shortest: Route, max_detour_pct: float
) -> Optional[Route]:
    """The lowest-exposure route that is at most `max_detour_pct` longer.

    The most human way to state the problem: "get me somewhere safer, but I am
    not walking more than 25% further." Turns the abstract alpha into a
    promise the user can actually hold the system to.
    """
    base = shortest.length_m
    if base <= 0:
        return shortest
    budget = base * (1.0 + max_detour_pct / 100.0)
    admissible = [r for r in routes if r.length_m <= budget + 1e-6]
    if not admissible:
        return shortest
    return min(admissible, key=lambda r: (r.exposure, r.length_m))
