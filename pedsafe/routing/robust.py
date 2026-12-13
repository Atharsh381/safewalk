"""
Risk-averse route candidates and scenario-based route evaluation (gap N4).

WHAT IS EXACT AND WHAT IS A HEURISTIC
-------------------------------------
* Each single route is EXACT for its own objective: Dijkstra minimises
  sum_e L_e (1 + lambda (mu_e + kappa sigma_e)), which is length-additive and
  non-negative.
* Route CVaR is NOT additive over edges, so it is not optimised exactly.
  Candidates come from an (alpha x kappa) grid plus Yen's k-shortest loopless
  alternatives; each is scored on joint scenarios (correlation preserved) and
  the Pareto set over (length, E[X], CVaR) is returned. Describe this as a
  heuristic candidate-generation scheme in the paper.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from ..network.graph import RoadNetwork
from .dijkstra import Route, _cost_risk_fn, dijkstra, edge_cost, lambda_from_alpha


# ---------------------------------------------------------------------------
# Yen's k-shortest loopless paths (implemented here; no networkx dependency)
# ---------------------------------------------------------------------------


def _route_from(network, risk_field, nodes, edges, alpha, kappa, cost) -> Route:
    risk = (lambda i: 0.0) if risk_field is None else risk_field.edge_risk
    return Route(
        nodes=list(nodes), edge_indices=list(edges),
        edge_risks=[risk(i) for i in edges],
        edge_lengths=[network.edges[i].length_m for i in edges],
        alpha=alpha, cost=cost, source=nodes[0], target=nodes[-1],
        kappa_sigma=kappa,
    )


def k_shortest_routes(
    network: RoadNetwork,
    risk_field,
    source: str,
    target: str,
    k: int = 4,
    alpha: float = 0.5,
    kappa_sigma: float = 0.0,
) -> List[Route]:
    """Yen (1971): the k cheapest loopless paths under the same cost."""
    first = dijkstra(network, risk_field, source, target, alpha=alpha,
                     kappa_sigma=kappa_sigma)
    if first is None or k <= 1:
        return [first] if first else []
    lam = lambda_from_alpha(alpha)
    crisk = _cost_risk_fn(risk_field, kappa_sigma)

    def ecost(i: int) -> float:
        return edge_cost(network.edges[i].length_m, crisk(i), lam)

    A: List[Route] = [first]
    B: List[Tuple[float, int, Tuple[str, ...], List[int]]] = []
    seen = {tuple(first.nodes)}
    counter = 0
    while len(A) < k:
        prev = A[-1]
        for j in range(len(prev.nodes) - 1):
            spur = prev.nodes[j]
            root_nodes = prev.nodes[: j + 1]
            root_edges = prev.edge_indices[:j]
            banned_e = {
                p.edge_indices[j] for p in A
                if len(p.nodes) > j + 1 and p.nodes[: j + 1] == root_nodes
            }
            banned_n = set(root_nodes[:-1])
            sp = dijkstra(network, risk_field, spur, target, alpha=alpha,
                          kappa_sigma=kappa_sigma, banned_edges=banned_e,
                          banned_nodes=banned_n)
            if sp is None:
                continue
            nodes = tuple(root_nodes[:-1] + sp.nodes)
            if nodes in seen:
                continue
            seen.add(nodes)
            edges = root_edges + sp.edge_indices
            total = sum(ecost(i) for i in root_edges) + sp.cost
            counter += 1
            heapq.heappush(B, (total, counter, nodes, edges))
        if not B:
            break
        total, _, nodes, edges = heapq.heappop(B)
        A.append(_route_from(network, risk_field, nodes, edges, alpha,
                             kappa_sigma, total))
    return A


# ---------------------------------------------------------------------------
# Scenario-scored candidates and the 3-objective Pareto set
# ---------------------------------------------------------------------------


@dataclass
class ScoredRoute:
    route: Route
    risk: Dict[str, float]
    origins: List[str] = field(default_factory=list)  # which generator found it

    @property
    def length_m(self) -> float:
        return self.route.length_m

    def to_dict(self) -> dict:
        return {**self.route.to_dict(), "scenario_risk": self.risk,
                "found_by": self.origins}


def risk_averse_candidates(
    network: RoadNetwork,
    risk_field,
    source: str,
    target: str,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.9),
    kappas: Sequence[float] = (0.0, 0.5, 1.0, 2.0),
    k_shortest: int = 4,
    yen_alpha: float = 0.5,
    beta: Optional[float] = None,
) -> List[ScoredRoute]:
    """Generate distinct candidates and score each on the joint scenarios."""
    if not hasattr(risk_field, "route_risk_summary"):
        raise TypeError("risk_averse_candidates needs a NetworkRiskField")
    found: Dict[Tuple[str, ...], ScoredRoute] = {}

    def add(r: Optional[Route], tag: str) -> None:
        if r is None:
            return
        key = tuple(r.nodes)
        if key not in found:
            found[key] = ScoredRoute(r, risk_field.route_risk_summary(r, beta), [tag])
        else:
            found[key].origins.append(tag)

    for a in alphas:
        for kp in kappas:
            add(dijkstra(network, risk_field, source, target, alpha=a,
                         kappa_sigma=kp), f"alpha={a},kappa={kp}")
    if k_shortest > 1:
        for i, r in enumerate(k_shortest_routes(
                network, risk_field, source, target, k=k_shortest,
                alpha=yen_alpha)):
            add(r, f"yen#{i + 1}")
    out = list(found.values())
    out.sort(key=lambda s: s.length_m)
    return out


def pareto_3d(cands: Sequence[ScoredRoute]) -> List[ScoredRoute]:
    """Keep candidates not dominated on (length, E[X], CVaR)."""
    def obj(c: ScoredRoute) -> Tuple[float, float, float]:
        return (c.length_m, c.risk["mean"], c.risk["cvar"])

    keep = []
    for c in cands:
        oc = obj(c)
        dominated = False
        for o in cands:
            if o is c:
                continue
            oo = obj(o)
            if all(x <= y + 1e-9 for x, y in zip(oo, oc)) and any(
                    x < y - 1e-9 for x, y in zip(oo, oc)):
                dominated = True
                break
        if not dominated:
            keep.append(c)
    keep.sort(key=lambda s: s.length_m)
    return keep


def lowest_cvar_within_detour(
    cands: Sequence[ScoredRoute], shortest_length_m: float, max_detour_pct: float
) -> Optional[ScoredRoute]:
    """Equal-detour comparison used for H3: lowest tail risk under a budget."""
    budget = shortest_length_m * (1.0 + max_detour_pct / 100.0)
    ok = [c for c in cands if c.length_m <= budget + 1e-6]
    if not ok:
        return None
    return min(ok, key=lambda c: (c.risk["cvar"], c.risk["mean"], c.length_m))
