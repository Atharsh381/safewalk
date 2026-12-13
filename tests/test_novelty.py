"""
Tests for the novelty modules (NOVELTY.md, C1-C6).

They pin down PROPERTIES (preserved marginals, likelihood-ratio identities,
kernel normalisation, finite-sample conformal coverage, parameter recovery on
clean data), not smoke numbers, which are meaningless by construction.

    python -m pytest -q tests/test_novelty.py
    python tests/test_novelty.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pedsafe.config import RiskConfig, UncertaintyConfig  # noqa: E402
from pedsafe.detection.calibration import CalibrationArtifact, softmax  # noqa: E402
from pedsafe.evaluation import conformal  # noqa: E402
from pedsafe.evaluation import decision_ablation as C1  # noqa: E402
from pedsafe.evaluation import equity_audit as C3  # noqa: E402
from pedsafe.evaluation import voi  # noqa: E402
from pedsafe.evaluation.routing_eval import sample_pairs  # noqa: E402
from pedsafe.evaluation.smoke import smoke_classifier, smoke_incidents  # noqa: E402
from pedsafe.geo.benchmark import ClipBank, attach_cameras, build_benchmark  # noqa: E402
from pedsafe.geo.release import export_release  # noqa: E402
from pedsafe.network.graph import build_virtual_network  # noqa: E402
from pedsafe.risk import soft_hawkes as H  # noqa: E402
from pedsafe.risk.field_variants import (  # noqa: E402
    CameraPresenceField, decorrelate, empirical_background_beta, rebackground,
    retemper_probs,
)
from pedsafe.risk.network_field import build_network_risk_field  # noqa: E402
from pedsafe.risk.posterior import sensor_from_config  # noqa: E402
from pedsafe.risk.simulate import simulate_detections  # noqa: E402
from pedsafe.routing.dijkstra import shortest_path  # noqa: E402
from pedsafe.taxonomy import NORMAL_CLASS, UCF_CRIME_CLASSES  # noqa: E402

T0 = 1_750_000_000.0
T1 = T0 + 45 * 86400
T2 = T0 + 60 * 86400

_CACHE: dict = {}


def _field():
    if "field" not in _CACHE:
        net = build_virtual_network()
        dets = simulate_detections(net)
        now = max(d.timestamp for d in dets)
        f = build_network_risk_field(net, dets, sensor_from_config(), RiskConfig(),
                                     UncertaintyConfig(), now=now)
        _CACHE["field"] = (net, dets, now, f)
    return _CACHE["field"]


def _smoke_bm(seed=0, **kw):
    net = build_virtual_network()
    inc = smoke_incidents(net, T0, T2, 7, n=600, hotspot_share=0.8)
    sc = smoke_classifier()
    cal = sc.calibration()
    bm = build_benchmark(net, inc, sc.clip_bank_raw(), T0, T1, T2, camera_fraction=0.10,
                         seed=seed, **kw)
    attach_cameras(net, bm.cameras)
    return net, bm, cal, sc


# ---------------------------------------------------------------------------
# field_variants
# ---------------------------------------------------------------------------


def test_decorrelate_keeps_marginals_and_matches_independent_sd():
    net, _, _, f = _field()
    d = decorrelate(f, seed=1)
    assert np.allclose(f._mean, d._mean)
    assert np.allclose(f._std, d._std, atol=1e-5)
    ids = sorted(net.nodes)
    r = shortest_path(net, ids[0], ids[-1], f)
    s_joint = f.route_risk_summary(r)
    s_ind = d.route_risk_summary(r)
    # Decorrelated draws reproduce the analytic independent SD (within MC error).
    assert abs(s_ind["std"] - s_joint["std_if_independent"]) / s_joint["std_if_independent"] < 0.25
    assert s_joint["std"] > s_ind["std"]


def test_variants_do_not_modify_input_field():
    _, _, _, f = _field()
    before = f._mean.copy(), f._scen.copy()
    for m in ("zero", "constant", "empirical"):
        rebackground(f, m)
    decorrelate(f, 3)
    assert np.array_equal(before[0], f._mean) and np.array_equal(before[1], f._scen)


def test_zero_background_removes_risk_where_no_camera_reaches():
    _, _, _, f = _field()
    z = rebackground(f, "zero")
    no_cov = f._coverage < 1e-9
    if no_cov.any():
        assert np.allclose(z._mean[no_cov], 0.0)
    c = rebackground(f, "constant")
    assert c._std[f._coverage < 1e-9].max(initial=0.0) < 1e-3


def test_empirical_background_is_on_camera_scale():
    _, _, _, f = _field()
    a, b = empirical_background_beta(f)
    r = [cr.risk for cid, cr in f.camera_risks.items() if f.posteriors[cid].is_observed]
    assert abs(a / (a + b) - float(np.mean(r))) < 1e-6
    e = rebackground(f, "empirical")
    assert e.ucfg.background == "coverage_weighted"
    fixed = rebackground(f, "empirical", beta=(1.0, 9.0))
    assert fixed.ucfg.unobserved_beta_a == 1.0


def test_retemper_roundtrip_and_softmax_identity():
    z = np.array([[2.0, -1.0, 0.5]])
    names = ["a", "b", "c"]
    p_T = {n: float(v) for n, v in zip(names, softmax(z, 2.0)[0])}
    p_1 = retemper_probs(p_T, 2.0, 1.0)
    assert np.allclose([p_1[n] for n in names], softmax(z, 1.0)[0], atol=1e-9)
    back = retemper_probs(p_1, 1.0, 2.0)
    assert np.allclose([back[n] for n in names], [p_T[n] for n in names], atol=1e-9)


def test_camera_presence_field_lower_near_cameras():
    net, _, _, _ = _field()
    cp = CameraPresenceField(net)
    r = np.array(cp.all_edge_risks())
    assert r.min() >= 0 and r.max() <= 1
    assert r[cp.coverage > 0.5].mean() < r[cp.coverage < 0.05].mean()


# ---------------------------------------------------------------------------
# soft_hawkes
# ---------------------------------------------------------------------------


def test_hour_exposure_and_kernel_normalisation():
    assert abs(H._hour_exposure(0.0, 2.5).sum() - 2.5) < 1e-9
    assert abs(H._hour_exposure(0.3, 0.31).sum() - 0.01) < 1e-9
    net = build_virtual_network()
    ids = sorted(net.cameras)
    D = H.camera_distance_matrix(net, ids)
    assert np.allclose(D, D.T) and np.all(np.diag(D) == 0)
    K = H.spatial_kernel(D, 250.0)
    assert np.allclose(K.sum(axis=0), 1.0)


def test_hawkes_recovers_parameters_on_clean_data():
    net = build_virtual_network()
    ids = sorted(net.cameras)
    D = H.camera_distance_matrix(net, ids)
    rng = np.random.default_rng(101)
    tp = H.default_true_params(len(ids), rng)
    ev = H.simulate_network_hawkes(tp, D, 365.0, rng)
    f = H.fit_soft_hawkes(ev, D, "hard")
    assert abs(f.params.kappa - tp.kappa) < 0.1
    assert abs(f.params.sigma_m - tp.sigma_m) / tp.sigma_m < 0.15
    assert abs(f.params.mu.sum() - tp.mu.sum()) / tp.mu.sum() < 0.2


def test_mark_lr_reduces_to_closed_form_without_platt():
    m = H.MarkModel(rho=0.3, recall=0.6, far=0.1)
    p = np.array([0.2, 0.5, 0.9])
    expect = (p / (1 - p)) / (0.3 / 0.7) * (0.1 / 0.6)
    assert np.allclose(m.likelihood_ratio(p), expect)


def test_platt_mark_model_makes_lr_valid_on_fired_false_clips():
    sc = smoke_classifier()
    T = sc.calibration().temperature
    P = sc.val_probs(T)
    ni = sc.class_names.index(NORMAL_CLASS)
    fired = (P.argmax(1) != ni) & (P.max(1) >= 0.5)
    false = fired & (sc.val_labels == ni)
    p = 1 - P[:, ni]
    raw = H.MarkModel.from_probs(P, sc.val_labels, sc.class_names, fit_platt=False)
    cal = H.MarkModel.from_probs(P, sc.val_labels, sc.class_names)
    # A likelihood ratio f_R/f_F must average ~1 under f_F.
    e_raw = raw.likelihood_ratio(p[false]).mean()
    e_cal = cal.likelihood_ratio(p[false]).mean()
    assert cal.platt_fitted
    assert abs(e_cal - 1.0) < abs(e_raw - 1.0)


def test_mixture_prior_beats_hard_threshold_on_background_rate():
    sc = smoke_classifier()
    T = sc.calibration().temperature
    bank = ClipBank.from_arrays(softmax(sc.test_logits, T), sc.test_labels, sc.class_names)
    det = H.DetectorSim.from_clip_bank(bank)
    mark = H.MarkModel.from_probs(sc.val_probs(T), sc.val_labels, sc.class_names)
    net = build_virtual_network()
    ids = sorted(net.cameras)
    D = H.camera_distance_matrix(net, ids)
    rng = np.random.default_rng(1)
    truth = H.simulate_network_hawkes(H.default_true_params(len(ids), rng), D, 150.0, rng)
    obs = det.observe(truth, 2.0, np.random.default_rng(2))
    oracle = H.fit_soft_hawkes(obs.subset(obs.real), D, "hard").params.mu.sum()
    hard = H.fit_soft_hawkes(obs, D, "hard").params.mu.sum()
    mix = H.fit_soft_hawkes(obs, D, "mixture_prior", mark=mark)
    assert abs(mix.params.mu.sum() - oracle) < abs(hard - oracle)
    # Shrinkage keeps every camera's background positive (no collapse).
    assert mix.params.mu.min() > 1e-4
    with_lr = H.event_classification(mix.r, obs.real)
    assert with_lr["mean_r_real"] > with_lr["mean_r_false"]


def test_event_stream_rejects_out_of_window_times():
    try:
        H.EventStream(np.array([1.0, 5.0]), np.array([0, 0]), np.ones(2), 4.0, ["a"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---------------------------------------------------------------------------
# decision_ablation
# ---------------------------------------------------------------------------


def test_map_metrics_perfect_score_and_pai():
    L = np.ones(10)
    y = np.zeros(10)
    y[:2] = 3
    score = np.linspace(1, 0, 10) * 0.9 + 0.05
    m = C1.map_metrics(score, L, y, y)
    assert m["auc"] == 1.0
    assert m["pai@10"] > 1.0


def test_edge_incident_counts_assigns_each_incident_once():
    net, bm, _, _ = _smoke_bm()
    counts = C1.edge_incident_counts(net, bm.test_incidents, buffer_m=1e6)
    assert counts.sum() == sum(max(1, i.count) for i in bm.test_incidents)


def test_oracle_mix_endpoints():
    sc = smoke_classifier()
    bank = sc.clip_bank_raw()
    same = C1.mix_bank_with_oracle(bank, 0.0)
    cls, rows = next(iter(bank.entries.items()))
    assert same.entries[cls][0][1] == rows[0][1] or np.allclose(
        list(same.entries[cls][0][1].values()), list(rows[0][1].values()))
    perfect = C1.mix_bank_with_oracle(bank, 1.0)
    for c, rs in perfect.entries.items():
        assert all(abs(p[c] - 1.0) < 1e-12 for _, p in rs)
    cal = C1.mix_calibration_with_oracle(sc.calibration(), 1.0)
    C = np.asarray(cal.confusion_counts)
    assert np.allclose(C, np.diag(np.diag(C)))


def test_ablation_instance_runs_and_has_all_cells():
    net, bm, cal, _ = _smoke_bm()
    pairs = sample_pairs(net, 4, seed=0)
    spec = C1.AblationSpec(alphas=(0.0, 0.75), kappas=(0.0, 1.0), k_shortest=1)
    inst = C1.run_instance(net, bm, cal, 1.0, pairs, spec,
                           ucfg=UncertaintyConfig(n_scenarios=60))
    assert len(inst["cells"]) == 4 * 2 * 4
    assert set(inst["baselines"]) == {"shortest", "camera_presence", "legacy"}
    S = C1.summarise([inst])
    assert C1.REFERENCE_CELL in S["table"]
    assert f"{C1.REFERENCE_CELL} vs shortest" in S["tests_vs_reference"]
    # Same map for joint vs independent: structure changes routes, not means.
    a = S["table"]["raw|joint|zero"]["map_auc"]
    b = S["table"]["raw|independent|zero"]["map_auc"]
    assert a == b or (math.isnan(a) and math.isnan(b))


def test_benchmark_accepts_fixed_cameras():
    net = build_virtual_network()
    cams = C3.place_cameras_uniform(net, 5, seed=0)
    inc = smoke_incidents(net, T0, T2, 7, n=200)
    bm = build_benchmark(net, inc, smoke_classifier().clip_bank_raw(), T0, T1, T2,
                         cameras=cams)
    assert [c.id for c in bm.cameras] == [c.id for c in cams]


# ---------------------------------------------------------------------------
# equity_audit
# ---------------------------------------------------------------------------


def test_gini_and_concentration_index_properties():
    assert abs(C3.gini([1, 1, 1, 1])) < 1e-12
    assert C3.gini([0, 0, 0, 100]) > 0.7
    h = [1, 2, 3, 4, 5]
    assert C3.concentration_index(h, [1, 2, 3, 4, 5]) > 0
    assert C3.concentration_index(h, [5, 4, 3, 2, 1]) < 0


def test_avoidance_burden_zero_when_routes_unchanged():
    net, _, _, _ = _field()
    ids = sorted(net.nodes)
    sp = shortest_path(net, ids[0], ids[-1])
    b = C3.avoidance_burden(net, [(sp, sp)], C3.edge_areas_grid(net, 400.0))
    assert b and all(v["burden"] == 0 and v["net_change"] == 0 for v in b.values())


def test_camera_layouts_have_requested_size_and_distinct_nodes():
    net = build_virtual_network()
    for cams in (C3.place_cameras_uniform(net, 9, 0), C3.place_cameras_clustered(net, 9, 0)):
        assert len(cams) == 9 and len({c.node_id for c in cams}) == 9


# ---------------------------------------------------------------------------
# voi
# ---------------------------------------------------------------------------


def test_voi_scores_nonnegative_and_selection_runs():
    net, bm, cal, _ = _smoke_bm()
    dets, sensor = C1.evidence_inputs("confusion_deploy", bm.detections, cal, 1.0, 0.95)
    bm.detections = dets
    ucfg = UncertaintyConfig(n_scenarios=60)
    ids = [c.id for c in bm.cameras]
    init = ids[: max(2, len(ids) // 3)]
    pairs = sample_pairs(net, 4, seed=0)
    fld = voi.field_for_monitored(net, dets, init, sensor, RiskConfig(), ucfg, T1)
    dec = voi.decide(net, fld, pairs, 25.0)
    cand = [c for c in ids if c not in init]
    sc = voi.voi_scores(voi.augmented_field(fld, cand), dec, cand)
    assert all(v["evpi"] >= 0 and v["var_reduction"] >= 0 for v in sc.values())
    res = voi.run_selection(net, bm, sensor, pairs, init, 1, RiskConfig(), ucfg,
                            policies=("voi_evpi", "random"), n_random=1)
    assert len(res["curves"]["voi_evpi"]["curve"]) == 2


# ---------------------------------------------------------------------------
# conformal
# ---------------------------------------------------------------------------


def test_conformal_quantile_finite_sample_rule():
    s = list(range(1, 10))  # n = 9
    assert conformal.conformal_quantile(s, 0.2) == 8  # ceil(10 * 0.8) = 8th smallest
    assert conformal.conformal_quantile([1.0], 0.2) == float("inf")


def test_split_conformal_covers_on_exchangeable_data():
    rng = np.random.default_rng(0)
    n, W = 200, 6
    mean = rng.uniform(1, 5, n)
    sd = np.full(n, 0.2)  # deliberately too narrow: MC intervals under-cover
    wins = []
    for _ in range(W):
        y = mean + rng.normal(0, 1.0, n)
        wins.append({"mean": mean, "sd": sd, "q10": mean - 1.28 * sd,
                     "q90": mean + 1.28 * sd, "y": y})
    r = conformal.rolling_route_conformal(wins, alpha=0.2)
    assert r["summary"]["monte_carlo_coverage"] < 0.5
    assert abs(r["summary"]["split_conformal_coverage"] - 0.8) < 0.08


# ---------------------------------------------------------------------------
# release
# ---------------------------------------------------------------------------


def test_release_manifest_hashes_match(tmp_path=None):
    import hashlib
    import tempfile

    net, bm, _, _ = _smoke_bm()
    out = Path(tmp_path) if tmp_path else Path(tempfile.mkdtemp())
    export_release(bm, out / "rel")
    man = json.loads((out / "rel" / "manifest.json").read_text())
    for name, info in man["files"].items():
        h = hashlib.sha256((out / "rel" / name).read_bytes()).hexdigest()
        assert h == info["sha256"]
    assert "SIMULATED COUPLING" in (out / "rel" / "DATASHEET.md").read_text()
    head = (out / "rel" / "detections.csv").read_text().splitlines()[0]
    assert "clip_id" in head and "video" not in head


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
