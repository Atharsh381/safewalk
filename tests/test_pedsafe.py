"""
Tests for the risk and routing half of the system.

These are not box-ticking tests. Each one pins down a property that, if it
broke, would make the system quietly wrong rather than loudly broken -- the
kind of failure that survives all the way into a report.

Run:  python -m pytest tests/ -v
      python tests/test_pedsafe.py     (no pytest needed)
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pedsafe.config import Config, NetworkConfig, RiskConfig, RoutingConfig
from pedsafe.network.graph import Node, RoadNetwork, build_virtual_network
from pedsafe.risk.scoring import (
    Detection,
    build_risk_field,
    compute_camera_risks,
    decay_factor,
    saturate,
)
from pedsafe.risk.simulate import assign_profiles, simulate_detections
from pedsafe.routing.dijkstra import (
    alpha_sweep,
    dijkstra,
    edge_cost,
    lambda_from_alpha,
    pareto_filter,
    shortest_path,
)
from pedsafe.routing.recommender import recommend
from pedsafe.taxonomy import (
    SEVERITY_WEIGHTS,
    UCF_CRIME_CLASSES,
    severity_of,
    validate_taxonomy,
)

DAY = 86_400.0
NOW = 1_700_000_000.0


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------


def test_taxonomy_is_consistent():
    validate_taxonomy()
    # Reduced from 14 to 8 classes: Vandalism, Burglary, Explosion, Shooting,
    # Assault, and Arson were removed as rare-in-Bengaluru deployment classes.
    assert len(UCF_CRIME_CLASSES) == 8
    assert severity_of("Normal") == 0.0
    # Bengaluru calibration: traffic is the top-weighted hazard, above every
    # offence class, because pedestrian road deaths dominate locally.
    assert severity_of("RoadAccidents") == 0.85
    assert severity_of("RoadAccidents") > severity_of("Robbery")
    # Violence against people must still outrank property crime, or the router
    # will detour around shops instead of around robberies.
    assert severity_of("Robbery") > severity_of("Stealing")
    assert severity_of("Abuse") > severity_of("Stealing")
    assert severity_of("Stealing") > severity_of("Shoplifting")
    assert severity_of("NotAClass") == 0.5  # documented fallback


# ---------------------------------------------------------------------------
# Risk maths
# ---------------------------------------------------------------------------


def test_decay_halves_at_the_half_life():
    assert decay_factor(0, 7) == 1.0
    assert abs(decay_factor(7, 7) - 0.5) < 1e-12
    assert abs(decay_factor(14, 7) - 0.25) < 1e-12
    assert decay_factor(1000, 7) > 0.0  # never negative, never exactly zero


def test_saturate_is_bounded_and_monotone():
    # Strictly increasing across the range that matters. Beyond roughly
    # 36*kappa, exp(-x/kappa) underflows to 0.0 in float64 and the result
    # rounds to exactly 1.0 -- so monotonicity is non-strict out there. That
    # is a property of floating point, not of the model, and it is harmless:
    # everything above that point is "maximally risky" either way.
    prev = -1.0
    for x in [0, 0.01, 0.05, 0.1, 0.3, 1.0, 3.0]:
        v = saturate(x, 0.15)
        assert 0.0 <= v <= 1.0
        assert v > prev
        prev = v
    for x in [10, 1000, 1e9]:
        assert prev <= saturate(x, 0.15) <= 1.0
    assert saturate(0, 0.15) == 0.0
    # x = kappa is the documented 63% point.
    assert abs(saturate(0.15, 0.15) - (1 - math.exp(-1))) < 1e-12


def test_normal_clips_add_exposure_but_not_risk():
    """The exposure denominator must count quiet clips.

    If it did not, a camera that watched all week and saw one fight would look
    exactly as dangerous as one that switched on, saw a fight, and switched off.
    """
    dets = [
        Detection("cam_a", NOW, "Fighting", 0.9),
        Detection("cam_a", NOW, "Normal", 1.0, count=500),
        Detection("cam_b", NOW, "Fighting", 0.9),
        Detection("cam_b", NOW, "Normal", 1.0, count=10),
    ]
    cfg = RiskConfig(calibration="fixed", kappa=0.01)
    risks = compute_camera_risks(dets, cfg, now=NOW)
    assert risks["cam_b"].risk > risks["cam_a"].risk
    assert risks["cam_a"].exposure > risks["cam_b"].exposure
    assert risks["cam_a"].n_detections == 1


def test_severity_changes_risk_ordering():
    """Same count and confidence, different crime -> different risk."""
    cfg = RiskConfig(calibration="fixed", kappa=0.01)
    dets = [
        Detection("cam_bad", NOW, "Robbery", 0.9),
        Detection("cam_bad", NOW, "Normal", 1.0, count=200),
        Detection("cam_mild", NOW, "Shoplifting", 0.9),
        Detection("cam_mild", NOW, "Normal", 1.0, count=200),
    ]
    risks = compute_camera_risks(dets, cfg, now=NOW)
    assert risks["cam_bad"].risk > risks["cam_mild"].risk


def test_recent_crime_outweighs_old_crime():
    cfg = RiskConfig(calibration="fixed", kappa=0.01, half_life_days=7.0)
    dets = [
        Detection("cam_new", NOW - 0.5 * DAY, "Robbery", 0.9),
        Detection("cam_new", NOW, "Normal", 1.0, count=200),
        Detection("cam_old", NOW - 40 * DAY, "Robbery", 0.9),
        Detection("cam_old", NOW, "Normal", 1.0, count=200),
    ]
    risks = compute_camera_risks(dets, cfg, now=NOW)
    assert risks["cam_new"].risk > risks["cam_old"].risk


def test_stale_detections_are_dropped():
    cfg = RiskConfig(max_age_days=30.0)
    dets = [Detection("cam_a", NOW - 100 * DAY, "Robbery", 0.99)]
    risks = compute_camera_risks(dets, cfg, now=NOW, known_cameras=["cam_a"])
    assert risks["cam_a"].n_detections == 0
    assert risks["cam_a"].risk == 0.0


def test_unobserved_areas_are_not_scored_as_safe():
    """The single most consequential guard in the risk model.

    If unobserved streets scored 0 they would be the cheapest edges in the
    graph, and the router would confidently send pedestrians down every
    unlit alley that no camera watches.
    """
    net = RoadNetwork()
    net.add_node(Node("A", 0, 0))
    net.add_node(Node("B", 100, 0))
    net.add_edge("A", "B")
    cfg = RiskConfig(unobserved_prior=0.08)
    field = build_risk_field(net, [], cfg, now=NOW)
    assert field.risk_at(50_000, 50_000) >= 0.08 - 1e-9
    assert field.edge_risk(0) >= 0.08 - 1e-9


def test_risk_decays_with_distance_from_the_camera():
    net = build_virtual_network(NetworkConfig(grid_rows=4, grid_cols=4, seed=1))
    cam = next(iter(net.cameras.values()))
    cfg = RiskConfig(calibration="fixed", kappa=0.01, influence_sigma_m=150)
    dets = [Detection(cam.id, NOW, "Robbery", 0.95) for _ in range(20)]
    dets.append(Detection(cam.id, NOW, "Normal", 1.0, count=100))
    field = build_risk_field(net, dets, cfg, now=NOW)

    at_camera = field.risk_at(cam.x, cam.y)
    nearby = field.risk_at(cam.x + 150, cam.y)
    far = field.risk_at(cam.x + 2000, cam.y)
    assert at_camera > nearby > far
    assert far >= cfg.unobserved_prior - 1e-9


def test_risk_stays_in_range_under_stress():
    """Many overlapping severe cameras must not push risk above 1."""
    net = build_virtual_network(NetworkConfig(grid_rows=5, grid_cols=5, seed=2))
    dets = []
    for cam_id in net.cameras:
        dets += [Detection(cam_id, NOW, "Robbery", 0.99) for _ in range(50)]
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    for i in range(len(net.edges)):
        assert 0.0 <= field.edge_risk(i) <= 1.0


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


def test_generated_network_is_connected_and_reproducible():
    a = build_virtual_network(NetworkConfig(seed=5))
    b = build_virtual_network(NetworkConfig(seed=5))
    assert a.is_connected()
    assert len(a.nodes) == len(b.nodes) and len(a.edges) == len(b.edges)
    assert sorted(a.cameras) == sorted(b.cameras)
    # Same seed, same geometry, down to the coordinates.
    for nid in a.nodes:
        assert abs(a.nodes[nid].x - b.nodes[nid].x) < 1e-12


def test_network_round_trips_through_json(tmp_path=None):
    import tempfile

    net = build_virtual_network(NetworkConfig(grid_rows=5, grid_cols=5, seed=3))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "net.json"
        net.save(p)
        loaded = RoadNetwork.load(p)
    assert len(loaded.nodes) == len(net.nodes)
    assert len(loaded.edges) == len(net.edges)
    assert len(loaded.cameras) == len(net.cameras)


def test_edges_are_undirected_and_idempotent():
    net = RoadNetwork()
    net.add_node(Node("A", 0, 0))
    net.add_node(Node("B", 100, 0))
    net.add_edge("A", "B")
    net.add_edge("B", "A")  # same street, must not be added twice
    assert len(net.edges) == 1
    assert net.has_edge("A", "B") and net.has_edge("B", "A")
    assert abs(net.edges[0].length_m - 100.0) < 1e-9


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def test_alpha_to_lambda_mapping():
    assert lambda_from_alpha(0.0) == 0.0
    assert abs(lambda_from_alpha(0.5) - 1.0) < 1e-12
    assert abs(lambda_from_alpha(0.75) - 3.0) < 1e-12
    for bad in (-0.1, 1.0, 1.5):
        try:
            lambda_from_alpha(bad)
            assert False, f"alpha={bad} should have been rejected"
        except ValueError:
            pass


def test_cost_is_subdivision_invariant():
    """The property the multiplicative cost function exists to guarantee.

    Splitting a street in half must not change its cost. A weighted-sum cost
    over normalised per-edge risk fails this, which is why it is not used --
    with it, adding a node in the middle of a road silently changes the
    recommended route.
    """
    lam = 2.0
    whole = edge_cost(400.0, 0.6, lam)
    halves = edge_cost(200.0, 0.6, lam) + edge_cost(200.0, 0.6, lam)
    assert abs(whole - halves) < 1e-9


def test_alpha_zero_reproduces_the_shortest_path():
    net = build_virtual_network(NetworkConfig(grid_rows=6, grid_cols=6, seed=4))
    dets = simulate_detections(net, days=14, seed=4)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)
    a, b = nodes[0], nodes[-1]

    with_risk = dijkstra(net, field, a, b, alpha=0.0)
    without = dijkstra(net, None, a, b, alpha=0.0)
    assert with_risk.nodes == without.nodes
    assert abs(with_risk.length_m - without.length_m) < 1e-9


def test_higher_alpha_never_increases_risk_exposure():
    """Monotonicity: caring more about safety must not produce a riskier route.

    Not a tautology -- it holds only because the cost function is a genuine
    convex trade-off. It would fail for a mis-specified cost, so it is worth
    asserting on real graphs.
    """
    net = build_virtual_network(NetworkConfig(grid_rows=8, grid_cols=8, seed=6))
    dets = simulate_detections(net, days=21, seed=6)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)

    for a, b in [(nodes[0], nodes[-1]), (nodes[3], nodes[-7])]:
        routes = [
            dijkstra(net, field, a, b, alpha=al)
            for al in (0.0, 0.3, 0.6, 0.85, 0.95)
        ]
        for lo, hi in zip(routes, routes[1:]):
            assert hi.exposure <= lo.exposure + 1e-6
            assert hi.length_m >= lo.length_m - 1e-6


def test_route_is_a_valid_connected_path():
    net = build_virtual_network(NetworkConfig(grid_rows=7, grid_cols=7, seed=8))
    dets = simulate_detections(net, days=14, seed=8)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)
    r = dijkstra(net, field, nodes[0], nodes[-1], alpha=0.6)

    assert r.nodes[0] == nodes[0] and r.nodes[-1] == nodes[-1]
    assert len(r.edge_indices) == len(r.nodes) - 1
    assert len(set(r.nodes)) == len(r.nodes)  # a shortest path never revisits
    for (u, v), idx in zip(zip(r.nodes, r.nodes[1:]), r.edge_indices):
        e = net.edges[idx]
        assert {e.u, e.v} == {u, v}
        assert abs(e.length_m - net.nodes[u].distance_to(net.nodes[v])) < 1e-6
    assert abs(r.length_m - sum(r.edge_lengths)) < 1e-9


def test_source_equals_target():
    net = build_virtual_network(NetworkConfig(grid_rows=4, grid_cols=4, seed=9))
    r = dijkstra(net, None, "N0000", "N0000", alpha=0.5)
    assert r.nodes == ["N0000"]
    assert r.length_m == 0.0 and r.exposure == 0.0 and r.mean_risk == 0.0


def test_max_edge_risk_constraint_is_respected():
    net = build_virtual_network(NetworkConfig(grid_rows=8, grid_cols=8, seed=10))
    dets = simulate_detections(net, days=21, seed=10)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)
    cap = 0.6
    r = dijkstra(net, field, nodes[0], nodes[-1], alpha=0.5, max_edge_risk=cap)
    if r is not None:
        assert r.max_edge_risk <= cap + 1e-9
    # An impossible cap must return None, not a route that violates it.
    assert dijkstra(net, field, nodes[0], nodes[-1], alpha=0.5,
                    max_edge_risk=-1.0) is None


def test_unreachable_target_returns_none():
    net = RoadNetwork()
    net.add_node(Node("A", 0, 0))
    net.add_node(Node("B", 100, 0))
    net.add_node(Node("Z", 9999, 9999))  # deliberately isolated
    net.add_edge("A", "B")
    assert dijkstra(net, None, "A", "Z", alpha=0.0) is None


def test_dijkstra_matches_brute_force_on_a_small_graph():
    """Ground truth: enumerate every simple path and compare.

    Dijkstra is only correct because all weights are positive. This checks the
    implementation against the definition of the answer, not against another
    implementation of the same idea.
    """
    import itertools

    net = build_virtual_network(NetworkConfig(grid_rows=4, grid_cols=4,
                                              edge_dropout=0.0, n_diagonals=0,
                                              n_cameras=3, seed=13))
    dets = simulate_detections(net, days=10, seed=13)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    lam = lambda_from_alpha(0.5)

    src, dst = "N0000", "N0202"

    def all_paths(cur, goal, seen):
        if cur == goal:
            yield [cur]
            return
        if len(seen) > 7:  # bound the search
            return
        for nbr, _ in net.neighbours(cur):
            if nbr in seen:
                continue
            for rest in all_paths(nbr, goal, seen | {nbr}):
                yield [cur] + rest

    best = math.inf
    for path in all_paths(src, dst, {src}):
        total = 0.0
        for u, v in zip(path, path[1:]):
            i = net.edge_index_between(u, v)
            total += edge_cost(net.edges[i].length_m, field.edge_risk(i), lam)
        best = min(best, total)

    got = dijkstra(net, field, src, dst, alpha=0.5)
    assert got is not None
    assert got.cost <= best + 1e-6


def test_pareto_filter_removes_dominated_routes():
    net = build_virtual_network(NetworkConfig(grid_rows=8, grid_cols=8, seed=14))
    dets = simulate_detections(net, days=21, seed=14)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)
    routes = alpha_sweep(net, field, nodes[0], nodes[-1])
    kept = pareto_filter(routes)
    assert kept
    # On the frontier, longer must always mean safer.
    for a, b in zip(kept, kept[1:]):
        assert b.length_m >= a.length_m - 1e-9
        assert b.exposure <= a.exposure + 1e-9


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------


def test_recommendation_is_never_worse_than_the_shortest_route():
    net = build_virtual_network(NetworkConfig(seed=15))
    dets = simulate_detections(net, days=21, seed=15)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)

    for a, b in [(nodes[0], nodes[-1]), (nodes[10], nodes[-20]),
                 (nodes[5], nodes[100])]:
        rec = recommend(net, field, a, b, RoutingConfig(), strategy="knee")
        # It may cost distance, but it must never be both longer and riskier.
        worse_both = (
            rec.route.length_m > rec.shortest.length_m + 1e-6
            and rec.route.exposure > rec.shortest.exposure + 1e-6
        )
        assert not worse_both
        assert rec.narrative
        assert rec.explanation.verdict


def test_detour_budget_is_honoured():
    net = build_virtual_network(NetworkConfig(seed=16))
    dets = simulate_detections(net, days=21, seed=16)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)
    budget = 15.0
    rec = recommend(
        net, field, nodes[0], nodes[-1], RoutingConfig(),
        strategy="detour_budget", max_detour_pct=budget,
    )
    assert rec.comparison.distance_overhead_pct <= budget + 1e-6


def test_explanation_reports_what_it_avoided():
    net = build_virtual_network(NetworkConfig(seed=17))
    dets = simulate_detections(net, days=21, seed=17)
    field = build_risk_field(net, dets, RiskConfig(), now=NOW)
    nodes = sorted(net.nodes)
    rec = recommend(net, field, nodes[0], nodes[-1], RoutingConfig())

    if not rec.comparison.is_same_route:
        # Anything named as a reason must be a real camera with real evidence.
        for h in rec.explanation.avoided:
            assert h.camera.id in net.cameras
            assert h.camera_risk.risk > 0
            assert h.detour_length_m > 0


def test_config_round_trips(tmp_path=None):
    import tempfile

    cfg = Config()
    cfg.routing.alpha = 0.7
    cfg.risk.half_life_days = 3.0
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cfg.yaml"
        cfg.save(p)
        loaded = Config.load(p)
    assert loaded.routing.alpha == 0.7
    assert loaded.risk.half_life_days == 3.0
    assert loaded.fingerprint() == cfg.fingerprint()


def test_config_rejects_unknown_keys():
    try:
        Config.from_dict({"routing": {"alpha": 0.5, "typo_key": 1}})
        assert False, "unknown config keys must be rejected, not ignored"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _run_all() -> int:
    tests = [
        (name, fn) for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failures.append((name, f"assertion: {exc}"))
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")

    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        print("\nFailures:")
        for name, msg in failures:
            print(f"  {name}: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
