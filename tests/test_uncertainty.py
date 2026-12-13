"""Tests for the research-gap extensions (N1-N7)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pedsafe.config import Config, RiskConfig, UncertaintyConfig
from pedsafe.detection.calibration import (
    CalibrationArtifact, expected_calibration_error, fit_calibration, nll, softmax,
)
from pedsafe.evaluation.uncertainty_eval import (
    camera_window_calibration, holm, interval_coverage, paired_test,
    realised_exposure,
)
from pedsafe.geo.benchmark import (
    SIMULATED_COUPLING_BANNER, ClipBank, build_benchmark, project_latlng,
    unproject_xy,
)
from pedsafe.geo.crime_data import CrimeIncident
from pedsafe.network.graph import Camera, Node, RoadNetwork, build_virtual_network, bounded_dijkstra
from pedsafe.risk.network_field import build_network_risk_field, cvar
from pedsafe.risk.posterior import SensorModel, compute_camera_posteriors
from pedsafe.risk.scoring import Detection
from pedsafe.risk.simulate import simulate_detections
from pedsafe.routing.dijkstra import dijkstra
from pedsafe.routing.robust import k_shortest_routes, pareto_3d, risk_averse_candidates
from pedsafe.routing.explain import explain
from pedsafe.taxonomy import UCF_CRIME_CLASSES

NOW = 1_750_000_000.0
DAY = 86400.0


def _identity_sensor(normal_share=0.95):
    return SensorModel.from_artifact(CalibrationArtifact.identity(UCF_CRIME_CLASSES),
                                     normal_share)


@pytest.fixture(scope="module")
def world():
    net = build_virtual_network()
    dets = simulate_detections(net)
    now = max(d.timestamp for d in dets)
    f = build_network_risk_field(net, dets, _identity_sensor(),
                                 ucfg=UncertaintyConfig(n_scenarios=100), now=now)
    return net, dets, now, f


# -- config / detection ------------------------------------------------------

def test_config_roundtrip_and_validation():
    c = Config()
    assert Config.from_dict(c.to_dict()).uncertainty == c.uncertainty
    with pytest.raises(ValueError):
        UncertaintyConfig(distance="manhattan")


def test_detection_probs_backward_compatible():
    legacy = {"camera_id": "c", "timestamp": NOW, "crime_type": "Robbery",
              "confidence": 0.9}
    d = Detection.from_dict(legacy)
    assert d.probs is None and "probs" not in d.to_dict()
    d2 = Detection.from_dict({**legacy, "probs": {"Robbery": 0.9, "Normal": 0.1}})
    assert Detection.from_dict(d2.to_dict()).probs == {"Robbery": 0.9, "Normal": 0.1}


# -- N1 calibration ------------------------------------------------------------

def test_temperature_scaling_reduces_nll_on_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 8, 2000)
    logits = rng.normal(0, 1, (2000, 8))
    logits[np.arange(2000), y] += 1.0
    logits *= 4.0  # overconfident
    art = fit_calibration(logits, y, UCF_CRIME_CLASSES)
    assert art.temperature > 1.5
    assert art.metrics["nll_after"] < art.metrics["nll_before"]
    assert art.metrics["ece_after"] < art.metrics["ece_before"]
    np.testing.assert_allclose(art.C.sum(axis=1), 1.0)


def test_calibration_refuses_test_split():
    with pytest.raises(ValueError):
        fit_calibration(np.zeros((4, 8)), np.zeros(4, int), UCF_CRIME_CLASSES,
                        split_name="test")


def test_identity_sensor_passes_probabilities_through():
    s = SensorModel.from_artifact(CalibrationArtifact.identity(UCF_CRIME_CLASSES))
    d = Detection("c", NOW, "Robbery", 0.7,
                  probs={"Robbery": 0.7, "Normal": 0.3})
    e = s.true_class_evidence(d)
    assert e.sum() == pytest.approx(1.0)
    assert e[UCF_CRIME_CLASSES.index("Robbery")] == pytest.approx(0.7, abs=1e-3)


def test_confusion_shrinks_evidence_at_low_base_rate():
    # A classifier that calls Normal clips "Robbery" 20% of the time, at a
    # 99% Normal base rate, should NOT turn a Robbery call into ~1 robbery.
    n = len(UCF_CRIME_CLASSES)
    counts = np.eye(n) * 80
    ni, ri = UCF_CRIME_CLASSES.index("Normal"), UCF_CRIME_CLASSES.index("Robbery")
    counts[ni, ni], counts[ni, ri] = 80, 20
    art = CalibrationArtifact(UCF_CRIME_CLASSES, 1.0, counts.tolist(), smoothing=0.5)
    s = SensorModel.from_artifact(art, prior_normal_share=0.99)
    e = s.true_class_evidence(Detection("c", NOW, "Robbery", 1.0,
                                        probs={"Robbery": 1.0}))
    assert e[ri] < 0.5


def test_unknown_class_raises_clearly():
    with pytest.raises(ValueError, match="not in the calibration"):
        _identity_sensor().predicted_vector(Detection("c", NOW, "Arson", 0.9))


# -- N1/N3 posterior -----------------------------------------------------------

def _dets(cam, n, age_days, cls="Normal"):
    return [Detection(cam, NOW - age_days * DAY, cls, 1.0) for _ in range(n)]


def test_variance_shrinks_with_data_and_widens_with_age():
    s = _identity_sensor()
    few = compute_camera_posteriors(_dets("a", 10, 0.1), s, now=NOW)["a"]
    many = compute_camera_posteriors(_dets("a", 500, 0.1), s, now=NOW)["a"]
    stale = compute_camera_posteriors(_dets("a", 500, 60), s, now=NOW)["a"]
    assert many.var < few.var
    assert stale.var > many.var  # N3: old evidence -> less certain
    assert stale.effective_count < many.effective_count


def test_closed_form_moments_match_sampling():
    s = _identity_sensor()
    p = compute_camera_posteriors(_dets("a", 50, 0.1) + _dets("a", 5, 0.1, "Robbery"),
                                  s, now=NOW)["a"]
    x = p.sample_rates(np.random.default_rng(1), 200_000)
    assert x.mean() == pytest.approx(p.mu, rel=0.02)
    assert x.var() == pytest.approx(p.var, rel=0.05)


def test_unobserved_camera_is_not_observed():
    p = compute_camera_posteriors([], _identity_sensor(), now=NOW,
                                  known_cameras=["z"])["z"]
    assert not p.is_observed and p.n_clips == 0


# -- N5 network distance -------------------------------------------------------

def _line_network():
    net = RoadNetwork()
    for i in range(6):
        net.add_node(Node(f"n{i}", x=i * 100.0, y=0.0))
    for i in range(5):
        net.add_edge(f"n{i}", f"n{i+1}")
    return net


def test_bounded_dijkstra_distances_and_cutoff():
    d = bounded_dijkstra(_line_network(), "n0", cutoff_m=250.0, offset_m=10.0)
    assert d["n0"] == 10 and d["n2"] == pytest.approx(210)
    assert "n3" not in d


def test_network_kernel_decreases_with_graph_distance():
    net = _line_network()
    net.add_camera(Camera("c0", 0.0, 0.0, "cam", node_id="n0"))
    dets = _dets("c0", 50, 0.1) + _dets("c0", 20, 0.1, "Robbery")
    f = build_network_risk_field(net, dets, _identity_sensor(), now=NOW,
                                 ucfg=UncertaintyConfig(n_scenarios=50))
    risks = [f.edge_risk(i) for i in range(5)]
    assert all(a >= b - 1e-9 for a, b in zip(risks, risks[1:]))
    assert f.edge_coverage(0) > f.edge_coverage(4)


def test_network_kernel_blocks_leak_across_unconnected_gap():
    # Two streets 50 m apart but not connected (e.g. a river): the Euclidean
    # kernel leaks risk across, the network kernel does not.
    net = RoadNetwork()
    for nid, x, y in [("a0", 0, 0), ("a1", 100, 0), ("b0", 0, 50), ("b1", 100, 50)]:
        net.add_node(Node(nid, x=float(x), y=float(y)))
    net.add_edge("a0", "a1")
    net.add_edge("b0", "b1")
    net.add_camera(Camera("c", 50.0, 0.0, "cam", node_id="a0"))
    dets = _dets("c", 30, 0.1) + _dets("c", 30, 0.1, "Robbery")
    s = _identity_sensor()
    fn = build_network_risk_field(net, dets, s, now=NOW,
                                  ucfg=UncertaintyConfig(distance="network", n_scenarios=50))
    fe = build_network_risk_field(net, dets, s, now=NOW,
                                  ucfg=UncertaintyConfig(distance="euclidean", n_scenarios=50))
    b = net.edge_index_between("b0", "b1")
    assert fn.edge_coverage(b) == 0.0
    assert fe.edge_coverage(b) > 0.5


# -- N2 / N4 field and routing -------------------------------------------------

def test_field_outputs_are_valid(world):
    _, _, _, f = world
    assert np.all((f._scen >= 0) & (f._scen <= 1))
    assert np.all(f._std >= 0)


def test_correlation_makes_route_std_larger_than_independent(world):
    net, _, _, f = world
    ids = sorted(net.nodes)
    r = dijkstra(net, f, ids[0], ids[-1], alpha=0.5)
    s = f.route_risk_summary(r)
    assert s["std"] > s["std_if_independent"]
    assert s["q10"] <= s["mean"] <= s["q90"] and s["cvar"] >= s["mean"]


def test_kappa_zero_matches_expected_risk_routing(world):
    net, _, _, f = world
    ids = sorted(net.nodes)
    a = dijkstra(net, f, ids[0], ids[-1], alpha=0.6)
    b = dijkstra(net, f, ids[0], ids[-1], alpha=0.6, kappa_sigma=0.0)
    assert a.nodes == b.nodes and a.cost == pytest.approx(b.cost)


def test_kappa_needs_uncertain_field():
    from pedsafe.risk.scoring import build_risk_field
    net = build_virtual_network()
    legacy = build_risk_field(net, simulate_detections(net))
    ids = sorted(net.nodes)
    with pytest.raises(TypeError):
        dijkstra(net, legacy, ids[0], ids[-1], kappa_sigma=1.0)


def test_risk_averse_cost_increases_route_cost(world):
    net, _, _, f = world
    ids = sorted(net.nodes)
    a = dijkstra(net, f, ids[0], ids[-1], alpha=0.5)
    b = dijkstra(net, f, ids[0], ids[-1], alpha=0.5, kappa_sigma=2.0)
    assert b.cost >= a.cost - 1e-9


def test_yen_returns_distinct_loopless_paths_in_cost_order(world):
    net, _, _, f = world
    ids = sorted(net.nodes)
    ks = k_shortest_routes(net, f, ids[0], ids[-1], k=5, alpha=0.5)
    assert len(ks) == 5
    assert len({tuple(r.nodes) for r in ks}) == 5
    assert all(len(set(r.nodes)) == len(r.nodes) for r in ks)
    costs = [r.cost for r in ks]
    assert costs == sorted(costs)
    assert costs[0] == pytest.approx(dijkstra(net, f, ids[0], ids[-1], alpha=0.5).cost)


def test_pareto_3d_keeps_only_nondominated(world):
    net, _, _, f = world
    ids = sorted(net.nodes)
    c = risk_averse_candidates(net, f, ids[0], ids[-1], k_shortest=3)
    p = pareto_3d(c)
    assert 1 <= len(p) <= len(c)
    for a in p:
        for b in p:
            if a is b:
                continue
            assert not (b.length_m < a.length_m and b.risk["mean"] < a.risk["mean"]
                        and b.risk["cvar"] < a.risk["cvar"])


def test_cvar():
    x = np.arange(100.0)
    assert cvar(x, 0.9) == pytest.approx(np.mean(np.arange(90, 100)))


def test_explanation_includes_uncertainty(world):
    net, _, now, f = world
    ids = sorted(net.nodes)
    r = dijkstra(net, f, ids[0], ids[-1], alpha=0.7)
    s = dijkstra(net, f, ids[0], ids[-1], alpha=0.0)
    ex = explain(net, f, r, s, now=now)
    assert "How certain this is" in ex.narrative
    assert "uncertainty" in ex.to_dict()


# -- N6 benchmark ----------------------------------------------------------

def _bank():
    rng = np.random.default_rng(0)
    n = len(UCF_CRIME_CLASSES)
    y = np.repeat(np.arange(n), 10)
    lg = rng.normal(0, 1, (len(y), n))
    lg[np.arange(len(y)), y] += 2
    return ClipBank.from_arrays(softmax(lg), y, UCF_CRIME_CLASSES)


def _incidents(net, n=200, seed=0):
    rng = np.random.default_rng(seed)
    nodes = list(net.nodes.values())
    out = []
    for i in range(n):
        nd = nodes[rng.integers(len(nodes))]
        lat, lng = unproject_xy(net, nd.x, nd.y)
        out.append(CrimeIncident(lat, lng, NOW + rng.uniform(0, 20) * DAY,
                                 "robbery", "Robbery", incident_id=str(i)))
    return out


def test_projection_roundtrip():
    net = build_virtual_network()
    net.origin_lat, net.origin_lng = 41.88, -87.63
    lat, lng = unproject_xy(net, 350.0, -120.0)
    x, y = project_latlng(net, lat, lng)
    assert x == pytest.approx(350.0, abs=1e-6) and y == pytest.approx(-120.0, abs=1e-6)


def test_clip_bank_rejects_training_data():
    with pytest.raises(ValueError):
        ClipBank.from_arrays(np.ones((1, 8)) / 8, [0], UCF_CRIME_CLASSES,
                             source_split="train")


def test_benchmark_time_split_banner_and_real_locations(tmp_path):
    net = build_virtual_network()
    inc = _incidents(net)
    bm = build_benchmark(net, inc, _bank(), NOW, NOW + 14 * DAY, NOW + 20 * DAY,
                         camera_fraction=0.2, radius_m=60)
    assert all(i.timestamp < NOW + 14 * DAY for i in bm.fit_incidents)
    assert all(i.timestamp >= NOW + 14 * DAY for i in bm.test_incidents)
    assert all(d.timestamp < NOW + 14 * DAY for d in bm.detections)
    assert all(c.node_id in net.nodes for c in bm.cameras)  # real intersections
    assert all(d.probs for d in bm.detections)
    assert bm.meta["n_windows_with_incident"] > 0
    p = bm.save(tmp_path / "bm.json")
    assert SIMULATED_COUPLING_BANNER in p.read_text()


def test_shuffled_evidence_keeps_rows_but_moves_them():
    net = build_virtual_network()
    inc = _incidents(net)
    args = (net, inc, _bank(), NOW, NOW + 14 * DAY, NOW + 20 * DAY)
    a = build_benchmark(*args, camera_fraction=0.2, seed=3)
    b = build_benchmark(*args, camera_fraction=0.2, seed=3, shuffle_evidence=True)
    assert len(a.detections) == len(b.detections)
    assert [d.camera_id for d in a.detections] != [d.camera_id for d in b.detections]


# -- N7 / statistics -----------------------------------------------------------

def test_constant_predictor_has_auc_half():
    labels = {"a": np.array([0, 1, 0, 0]), "b": np.array([1, 0, 0, 0])}
    r = camera_window_calibration({"a": 0.2, "b": 0.2}, labels)
    assert r["auc"] == pytest.approx(0.5)


def test_realised_exposure_counts_nearby_only():
    net = _line_network()
    r = dijkstra(net, None, "n0", "n5", alpha=0.0)
    near = CrimeIncident(*unproject_xy(net, 250, 10), NOW, "x", "Robbery")
    far = CrimeIncident(*unproject_xy(net, 250, 400), NOW, "x", "Robbery")
    assert realised_exposure(net, r, [near, far], per_km=False) == pytest.approx(0.80)


def test_interval_coverage_and_stats():
    c = interval_coverage([0, 0, 0], [1, 1, 1], [0.5, 2, 0.9])
    assert c["coverage"] == pytest.approx(2 / 3)
    t = paired_test([5, 6, 7, 8, 9, 10], [4, 5, 6, 7, 8, 9])
    assert t["mean_diff"] == pytest.approx(-1) and t["ci95_high"] <= -1 + 1e-9
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["b"] >= adj["c"]
