"""Tests for incremental live updates (Problem A) and honest unknowns (Problem B).

Required by the brief:
  (a) a new detection at camera C raises mu and shrinks sigma on C's edges only
  (b) after all evidence at C expires, its edges revert to the unobserved state
  (c) unobserved edges share one u_s per scenario (correlation test)
  (d) the route narrative contains the unobserved-share sentence
plus the fallback/staleness path, the /api/live/clip hook, the incremental vs
batch equivalences, and the spec-1 gap (subdivision invariance of the
risk-averse cost).

On (a): "raises mu and shrinks sigma" is NOT true of every new detection. It
holds when the new evidence agrees with what the camera already shows. A
first detection at a fresh camera, or a surprising one, legitimately WIDENS
the posterior; a Shoplifting clip at a Robbery-heavy camera LOWERS mu. Both
counterexamples are pinned below so nobody "fixes" correct behaviour.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pedsafe.config import Config, RiskConfig, UncertaintyConfig
from pedsafe.detection.infer import detection_from_probs
from pedsafe.geo.city import City
from pedsafe.live import LiveEngine, QueueSource, ReplaySource, Source
from pedsafe.network.graph import Camera, Node, RoadNetwork, build_virtual_network
from pedsafe.risk.network_field import (
    KernelCache, NetworkRiskField, field_from_posteriors,
)
from pedsafe.risk.posterior import (
    IncrementalPosteriors, compute_camera_posteriors, sensor_from_config,
)
from pedsafe.risk.scoring import Detection, build_risk_field
from pedsafe.risk.simulate import simulate_detections
from pedsafe.routing.dijkstra import dijkstra, edge_cost, lambda_from_alpha
from pedsafe.routing.explain import explain
from pedsafe.taxonomy import UCF_CRIME_CLASSES

NOW = 1_750_000_000.0
DAY = 86_400.0
SENSOR = sensor_from_config(UncertaintyConfig())


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def rob(cam, t, n=1):
    return [Detection(cam, t, "Robbery", 0.95, probs={"Robbery": 0.95, "Normal": 0.05})
            for _ in range(n)]


def quiet(cam, t, n=1):
    return [Detection(cam, t, "Normal", 1.0, probs={"Normal": 0.97, "Robbery": 0.03})
            for _ in range(n)]


def line_net(n=30, spacing=100.0):
    """A straight street; camera C at x=300 m and D at x=2500 m. Their 500 m
    kernel footprints cannot overlap, so "C's edges only" is checkable."""
    net = RoadNetwork()
    for i in range(n):
        net.add_node(Node(f"n{i}", x=i * spacing, y=0.0))
    for i in range(n - 1):
        net.add_edge(f"n{i}", f"n{i+1}")
    net.add_camera(Camera("C", 300.0, 0.0, "C", node_id="n3"))
    net.add_camera(Camera("D", 2500.0, 0.0, "D", node_id="n25"))
    return net


def store_and_field(net, ucfg, dets, kappa=0.5, t=NOW):
    st = IncrementalPosteriors(SENSOR, ucfg, RiskConfig(), known_cameras=net.cameras,
                               valuation_time=t)
    for d in dets:
        st.add(d, t)
    f = field_from_posteriors(net, st.snapshot(), RiskConfig(), ucfg, kappa=kappa,
                              valuation_time=t)
    return st, f


# -- 1. incremental posterior store --------------------------------------------

def test_store_matches_batch_posterior_including_legacy_rows():
    """After revaluation the running sums equal compute_camera_posteriors,
    with probs-less legacy rows, multi-count rows, late arrivals and expiry."""
    rng = np.random.default_rng(1)
    cls = list(UCF_CRIME_CLASSES)
    ucfg = UncertaintyConfig(count_half_life_days=0.5)
    store = IncrementalPosteriors(SENSOR, ucfg, RiskConfig(), window_s=DAY)
    worst = 0.0
    for j in range(400):
        now = j * 600.0
        cam = f"c{rng.integers(0, 5)}"
        t = now + rng.normal(0, 900)  # jitter: out-of-order arrivals
        if rng.random() < 0.5:
            p = rng.dirichlet(np.ones(len(cls)))
            d = Detection(cam, t, cls[int(p.argmax())], float(p.max()),
                          probs=dict(zip(cls, p)), count=int(rng.integers(1, 3)))
        else:  # legacy: no probability vector
            d = Detection(cam, t, str(rng.choice(cls)), float(rng.uniform(.5, 1)))
        store.add(d, now)
        store.expire(now)
        if j % 50 == 49:
            store.revalue(now)
            batch = compute_camera_posteriors(store.detections(), SENSOR, ucfg=ucfg,
                                              rcfg=RiskConfig(max_age_days=1e9), now=now)
            snap = store.snapshot()
            for cid, p in batch.items():
                worst = max(worst, float(np.abs(p.alpha - snap[cid].alpha).max()))
                assert p.n_clips == snap[cid].n_clips
                assert p.newest_age_days == pytest.approx(snap[cid].newest_age_days)
    assert worst < 1e-10


def test_add_and_expire_touch_only_the_affected_camera():
    st = IncrementalPosteriors(SENSOR, UncertaintyConfig(), RiskConfig(),
                               window_s=3600.0, known_cameras=["A", "B"], valuation_time=0.0)
    st.add(rob("B", 0.0)[0], 0.0)
    before_b = st.posterior("B").alpha.copy()
    assert st.add(rob("A", 10.0)[0], 10.0) == "A"
    assert np.array_equal(st.posterior("B").alpha, before_b)
    st.add(rob("A", 4000.0)[0], 4000.0)
    assert st.expire(4000.0) == {"A", "B"}  # both had a clip older than 1 h


def test_full_expiry_reverts_exactly_to_alpha0():
    st = IncrementalPosteriors(SENSOR, UncertaintyConfig(), RiskConfig(),
                               window_s=3600.0, valuation_time=0.0)
    for i in range(50):
        st.add(rob("A", float(i))[0], float(i))
        st.add(quiet("A", float(i))[0], float(i))
    assert st.posterior("A").is_observed
    st.expire(10_000.0)
    p = st.posterior("A")
    assert np.array_equal(p.alpha, st.alpha0)  # exact, not "close"
    assert p.n_clips == 0 and not p.is_observed and p.newest_age_days is None


def test_rejects_unknown_classes_and_already_expired_clips():
    st = IncrementalPosteriors(SENSOR, UncertaintyConfig(), RiskConfig(),
                               window_s=60.0, valuation_time=0.0)
    assert st.add(Detection("A", 0.0, "Arson", 0.9), 0.0) is None
    assert st.n_skipped == 1
    assert st.add(rob("A", 0.0)[0], 1000.0) is None  # older than the window


# -- 2. incremental field -------------------------------------------------------

@pytest.mark.parametrize("background", ["uniform", "coverage_weighted"])
def test_a_new_detection_raises_mu_shrinks_sigma_on_C_edges_only(background):
    """Regime where the claim is true: C already shows a robbery-heavy mix and
    the new clips agree with it. Every OBSERVED footprint edge of C gets a
    higher mean and a lower std; every edge outside C's footprint is
    bit-for-bit unchanged (D's draws are not resampled)."""
    net = line_net()
    ucfg = UncertaintyConfig(n_scenarios=2000, background=background)
    dets = rob("C", NOW, 14) + quiet("C", NOW, 6) + quiet("D", NOW, 10) + rob("D", NOW, 3)
    st, f0 = store_and_field(net, ucfg, dets)
    p0 = st.posterior("C")
    for d in rob("C", NOW, 10):
        st.add(d, NOW)
    p1 = st.posterior("C")
    assert p1.mu > p0.mu and p1.var < p0.var  # closed form, camera level

    f1, stats = f0.with_camera_updates({"C": p1}, NOW)
    fp = f0.footprint("C")
    obs = fp[f0._observed[fp]]
    assert len(obs) >= 4
    assert np.all(f1._mean[obs] > f0._mean[obs])
    assert np.all(f1._std[obs] < f0._std[obs])
    outside = np.setdiff1d(np.arange(len(net.edges)), fp)
    assert np.array_equal(f0._scen[outside], f1._scen[outside])
    assert np.array_equal(f0._std[outside], f1._std[outside])
    assert stats["edges_updated"] == len(fp)


def test_counterexamples_new_evidence_can_widen_or_lower():
    """Correct Bayesian behaviour the (a) wording does not cover."""
    st = IncrementalPosteriors(SENSOR, UncertaintyConfig(), RiskConfig(),
                               known_cameras=["X", "Y"], valuation_time=NOW)
    a = st.posterior("X")
    st.add(rob("X", NOW)[0], NOW)
    b = st.posterior("X")
    assert b.var > a.var  # first detection at a fresh camera widens it
    for d in rob("Y", NOW, 20):
        st.add(d, NOW)
    c = st.posterior("Y")
    st.add(Detection("Y", NOW, "Shoplifting", 0.95,
                     probs={"Shoplifting": 0.95, "Normal": 0.05}), NOW)
    assert st.posterior("Y").mu < c.mu  # a milder crime lowers the mean rate


def test_b_after_all_evidence_at_C_expires_its_edges_are_unobserved_again():
    net = line_net()
    ucfg = UncertaintyConfig(n_scenarios=300)
    st = IncrementalPosteriors(SENSOR, ucfg, RiskConfig(), window_s=3600.0,
                               known_cameras=net.cameras, valuation_time=NOW)
    for d in rob("C", NOW, 5) + quiet("C", NOW, 5) + quiet("D", NOW + 3000, 8):
        st.add(d, NOW)
    f = field_from_posteriors(net, st.snapshot(), RiskConfig(), ucfg, kappa=0.5)
    fp = f.footprint("C")
    assert f._observed[fp].any()

    dirty = st.expire(NOW + 3700.0)  # C's clips leave the window; D's stay
    assert dirty == {"C"}
    pc = st.posterior("C")
    assert np.array_equal(pc.alpha, st.alpha0) and not pc.is_observed
    f2, _ = f.with_camera_updates({"C": pc}, NOW + 3700.0)

    u = f2._u.astype(np.float32)
    for e in fp.tolist():
        assert not f2.edge_observed(e)
        assert f2.edge_evidence_age(e) is None
        assert f2.edge_coverage(e) == 0.0
        assert np.array_equal(f2._scen[e], u)  # exactly the shared background
    # ...and identical to a field that never saw C's evidence at all.
    fresh = field_from_posteriors(net, st.snapshot(), RiskConfig(), ucfg, kappa=0.5)
    assert np.allclose(fresh._scen, f2._scen, atol=1e-7)
    assert np.array_equal(fresh._observed, f2._observed)


def test_incremental_field_equals_a_fresh_build_after_many_updates():
    net = build_virtual_network()
    ucfg = UncertaintyConfig(n_scenarios=120)
    cams = sorted(net.cameras)
    rng = np.random.default_rng(3)
    st = IncrementalPosteriors(SENSOR, ucfg, RiskConfig(), window_s=6 * 3600.0,
                               known_cameras=cams, valuation_time=NOW)
    f = field_from_posteriors(net, st.snapshot(), RiskConfig(), ucfg, kappa=0.3)
    for k in range(40):
        t = NOW + k * 900.0
        cam = cams[int(rng.integers(0, len(cams)))]
        dirty = {st.add((rob if rng.random() < .4 else quiet)(cam, t)[0], t)}
        dirty |= st.expire(t)
        f, _ = f.with_camera_updates({c: st.posterior(c) for c in dirty if c})
    fresh = field_from_posteriors(net, st.snapshot(), RiskConfig(), ucfg, kappa=0.3)
    assert np.allclose(fresh._scen, f._scen, atol=1e-6)
    assert np.allclose(fresh._mean, f._mean, atol=1e-7)
    assert np.array_equal(fresh._observed, f._observed)


def test_superseded_snapshot_refuses_updates_but_stays_readable():
    net = line_net()
    ucfg = UncertaintyConfig(n_scenarios=50)
    st, f0 = store_and_field(net, ucfg, rob("C", NOW, 3))
    mean0 = f0._mean.copy()
    f1, _ = f0.with_camera_updates({"C": st.posterior("C")})
    assert np.array_equal(f0._mean, mean0)  # old readers keep a consistent view
    with pytest.raises(RuntimeError):
        f0.with_camera_updates({"C": st.posterior("C")})


def test_c_unobserved_edges_share_one_background_draw_per_scenario():
    # Only C has evidence, so the far end of the street is genuinely uncovered.
    net = line_net()
    dets = rob("C", NOW, 5) + quiet("C", NOW, 20)
    _, f = store_and_field(net, UncertaintyConfig(n_scenarios=400), dets)
    zero = np.where(f._coverage == 0.0)[0]
    assert len(zero) >= 10
    u = f._u.astype(np.float32)
    assert all(np.array_equal(f._scen[e], u) for e in zero)  # ONE draw, shared
    assert np.corrcoef(f._scen[zero[0]], f._scen[zero[-1]])[0, 1] == pytest.approx(1.0)
    # The ablation draws independently per edge: correlation near 0.
    _, g = store_and_field(net, UncertaintyConfig(n_scenarios=400,
                                                  shared_unobserved=False), dets)
    zg = np.where(g._coverage == 0.0)[0]
    assert abs(np.corrcoef(g._scen[zg[0]], g._scen[zg[-1]])[0, 1]) < 0.2
    # Mean is the legacy 0.08 in expectation, but it is a WIDE distribution.
    lo, hi = f.background_interval()
    assert lo < 0.01 and hi > 0.18


def test_coverage_weighted_background_makes_observed_quiet_streets_certain():
    """Why the option exists: under the specified (uniform) formula a
    well-watched quiet street is about as uncertain as an unwatched one."""
    net = line_net()
    dets = quiet("C", NOW, 200)
    sig = {}
    for bg in ("uniform", "coverage_weighted"):
        _, f = store_and_field(net, UncertaintyConfig(n_scenarios=1000, background=bg), dets)
        near = f.footprint("C")[f._coverage[f.footprint("C")] > 0.9]
        unobs = np.where(~f._observed)[0]
        sig[bg] = (f._std[near].mean(), f._std[unobs].mean())
    assert sig["uniform"][0] > 0.8 * sig["uniform"][1]  # nearly as wide
    assert sig["coverage_weighted"][0] < 0.5 * sig["coverage_weighted"][1]


def test_kernel_cache_is_monotone_in_walking_distance():
    net = line_net()
    idx, w = KernelCache(net, RiskConfig(), "network").get("C")
    # Edges right of the camera, nearest first: weights strictly decrease.
    right = [(i, k) for i, k in zip(idx, w) if i >= 3]
    ws = [k for _, k in sorted(right)]
    assert all(a > b for a, b in zip(ws, ws[1:]))
    assert max(idx) <= 8  # 500 m cutoff on a 100 m grid


# -- 3. explanation -----------------------------------------------------------

def test_d_route_narrative_states_unobserved_share_and_unknown_stretches():
    net = line_net()
    _, f = store_and_field(net, UncertaintyConfig(n_scenarios=200),
                           rob("C", NOW, 4) + quiet("C", NOW, 20))
    r = dijkstra(net, f, "n0", "n29", alpha=0.5)
    ex = explain(net, f, r, r, now=NOW)
    assert "Unobserved share:" in ex.narrative
    assert "no camera coverage — risk is UNKNOWN, shown as wide interval" in ex.narrative
    assert ex.unobserved_stretches and ex.unobserved_fraction > 0.5
    # Mostly unobserved: no measured-looking band for the route's average.
    assert "UNKNOWN — mostly no camera coverage" in ex.narrative
    assert "(low)" not in ex.narrative.split("\n")[2]


def test_d_legacy_narrative_also_states_the_share_and_calls_the_prior_a_placeholder():
    net = build_virtual_network()
    f = build_risk_field(net, simulate_detections(net))
    ids = sorted(net.nodes)
    r = dijkstra(net, f, ids[0], ids[-1], alpha=0.5)
    ex = explain(net, f, r, r)
    assert "Unobserved share:" in ex.narrative
    if ex.unobserved_fraction > 0:
        assert "placeholder prior" in ex.narrative


# -- 4. live engine: incremental ticks, fallback, staleness ----------------------

def _city(engine="network"):
    net = build_virtual_network()
    dets = simulate_detections(net, days=1.0, clips_per_camera_per_day=24)
    cfg = Config()
    cfg.uncertainty = replace(cfg.uncertainty, engine=engine, n_scenarios=100)
    return City(network=net, detections=dets, config=cfg,
                reference_time=max(d.timestamp for d in dets), has_model_detections=True)


def test_engine_network_mode_updates_incrementally_then_revalues_on_drift():
    city = _city()
    clk = FakeClock()
    eng = LiveEngine(city, [ReplaySource(list(city.detections), 0.0, loop=False)],
                     speed=60.0, wall_clock=clk, sim_start=0.0, half_life_hours=1.0)
    assert isinstance(city.risk, NetworkRiskField) and not city.risk._observed.any()
    clk.t += 1.0  # one simulated minute
    assert eng.step() > 0
    assert eng.last_update_kind == "incremental" and eng.n_incremental == 1
    assert city.risk._observed.any()
    revals = eng.n_revaluations
    clk.t += 10.0  # 10 simulated minutes: 1 - 0.5**(1/6) = 11% > 5% drift
    eng.step()
    assert eng.n_revaluations == revals + 1


def test_fallback_serves_last_consistent_field_and_report_marks_staleness(monkeypatch):
    city = _city()
    clk = FakeClock()
    eng = LiveEngine(city, [], speed=1.0, wall_clock=clk, sim_start=NOW)
    cam = sorted(city.network.cameras)[0]
    eng.ingest(rob(cam, NOW))
    served = city.risk
    v = eng.version

    def boom(*a, **k):
        raise RuntimeError("simulated update failure")

    monkeypatch.setattr(NetworkRiskField, "with_camera_updates", boom)
    clk.t += 5
    with pytest.raises(RuntimeError):
        eng.ingest(rob(cam, NOW + 5))
    assert city.risk is served and eng.version == v  # last consistent map
    fs = eng.field_status()
    assert fs["stale"] and "simulated update failure" in fs["reasons"][0]
    assert fs["as_of"] == pytest.approx(NOW)

    from pedsafe.routing.recommender import recommend
    ids = sorted(city.network.nodes)
    rec = recommend(city.network, city.risk, ids[0], ids[-1], now=NOW, field_status=fs)
    assert "Risk map is STALE" in rec.narrative
    from datetime import datetime, timezone
    stamp = datetime.fromtimestamp(NOW, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    assert f"last updated at {stamp}" in rec.narrative

    monkeypatch.undo()
    clk.t += 5
    out = eng.ingest(rob(cam, NOW + 10))
    assert out["mode"] == "revaluation"  # full resync from the store
    assert not eng.field_status()["stale"] and eng.version == v + 1


class DeadStream(Source):
    name = "stream"

    def poll(self, sim_now):
        return []

    def status(self):
        return {"name": "stream", "camera_id": "cam9", "connected": False,
                "last_error": "IOError: stream ended or dropped"}


def test_stream_down_marks_the_map_stale():
    eng = LiveEngine(_city(), [DeadStream()], speed=1.0, wall_clock=FakeClock())
    fs = eng.field_status()
    assert fs["stale"] and "cam9 is disconnected" in fs["reasons"][0]


def test_queue_source_is_drained_on_the_next_tick():
    city = _city()
    clk = FakeClock()
    q = QueueSource()
    eng = LiveEngine(city, [q], speed=1.0, wall_clock=clk, sim_start=NOW)
    cam = sorted(city.network.cameras)[0]
    q.publish(rob(cam, NOW)[0])
    assert eng.step() == 1 and eng.last_update_kind == "incremental"
    assert q.status()["published"] == 1


# -- 5. conversion + HTTP hook --------------------------------------------------

def test_detection_from_probs_threshold_rule():
    d = detection_from_probs("c", NOW, {"Robbery": 0.55, "Normal": 0.45}, 0.6)
    assert d.crime_type == "Normal" and d.confidence == 1.0
    assert d.probs["Robbery"] == 0.55  # weak evidence is kept
    d = detection_from_probs("c", NOW, {"Robbery": 0.7, "Normal": 0.3}, 0.6)
    assert d.crime_type == "Robbery" and d.confidence == 0.7
    with pytest.raises(ValueError):
        detection_from_probs("c", NOW, {"Robbery": -0.1}, 0.6)


def test_live_clip_endpoint_end_to_end():
    from fastapi.testclient import TestClient

    from pedsafe.api import server

    saved = dict(server._state)
    city = _city()
    clk = FakeClock()
    eng = LiveEngine(city, [], speed=1.0, wall_clock=clk, sim_start=NOW)
    server.enable_live(eng)
    try:
        c = TestClient(server.app)
        cam = sorted(city.network.cameras)[0]
        v0 = eng.version
        r = c.post("/api/live/clip", json={"camera_id": cam,
                                           "probs": {"Robbery": 0.9, "Normal": 0.1}})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["mode"] == "incremental" and body["version"] == v0 + 1
        assert body["edges_updated"] > 0 and body["latency_ms"] < 2000
        assert body["detection"]["crime_type"] == "Robbery"

        ov = c.get("/api/risk-overlay").json()
        assert ov["field"]["engine"] == "network"
        segs = ov["segments"]
        assert any(s["observed"] for s in segs) and any(not s["observed"] for s in segs)
        assert all(s["evidence_age_days"] is None for s in segs if not s["observed"])

        bad = c.post("/api/live/clip", json={"camera_id": "nope", "probs": {"Normal": 1}})
        assert bad.status_code == 404
        logits = c.post("/api/live/clip", json={"camera_id": cam,
                                                "probs": {"Robbery": 3.2, "Normal": -1}})
        assert logits.status_code == 422
        unk = c.post("/api/live/clip", json={"camera_id": cam, "probs": {"Arson": 1.0}})
        assert unk.status_code == 422
        fut = c.post("/api/live/clip", json={"camera_id": cam, "probs": {"Normal": 1.0},
                                             "timestamp": NOW + 3600})
        assert fut.status_code == 422

        lat, lng = city.network.node_latlng(sorted(city.network.nodes)[0])
        lat2, lng2 = city.network.node_latlng(sorted(city.network.nodes)[-1])
        rt = c.post("/api/route", json={"source_latlng": {"lat": lat, "lng": lng},
                                        "destination_latlng": {"lat": lat2, "lng": lng2}})
        assert rt.status_code == 200, rt.text
        p = rt.json()
        assert p["field_status"]["live"] and not p["field_status"]["stale"]
        assert "Unobserved share:" in p["explanation"]
        assert p["recommended"]["display_band"] in (
            "unknown", "low", "moderate", "elevated", "high", "severe")
        for st in p["unobserved_stretches"]:
            assert len(st["path"]) >= 2 and st["q10"] <= st["q90"]
    finally:
        server._state.clear()
        server._state.update(saved)


def test_live_clip_needs_live_mode():
    from fastapi.testclient import TestClient

    from pedsafe.api import server

    saved = dict(server._state)
    server._state["live"] = None
    server._state["city"] = _city()
    try:
        r = TestClient(server.app).post("/api/live/clip",
                                        json={"camera_id": "x", "probs": {"Normal": 1}})
        assert r.status_code == 409
    finally:
        server._state.clear()
        server._state.update(saved)


BENGALURU = Path(__file__).resolve().parents[1] / "data" / "cities" / "bengaluru.json"


@pytest.mark.skipif(not BENGALURU.exists(), reason="Bengaluru bundle not present")
def test_single_camera_update_latency_on_bengaluru():
    """Target < 2 s for one camera on a CPU. Measured here end-to-end
    (evidence conversion + posterior + footprint recompute + swap)."""
    city = City.load(BENGALURU)
    city.config.uncertainty = replace(city.config.uncertainty, engine="network")
    recorded = sorted(city.detections, key=lambda d: d.timestamp)
    t_end = recorded[-1].timestamp
    eng = LiveEngine(city, [], speed=1.0, wall_clock=FakeClock(), sim_start=t_end,
                     window_hours=24.0)
    eng.ingest(recorded)  # warm start with the recorded evidence
    cam = recorded[-1].camera_id
    lat = []
    for _ in range(10):
        out = eng.ingest(rob(cam, t_end))
        assert out["mode"] == "incremental"
        lat.append(out["latency_ms"])
    assert max(lat) < 2000.0
    print(f"\n  Bengaluru single-camera update: median {np.median(lat):.1f} ms, "
          f"max {max(lat):.1f} ms, {out['edges_updated']} edges")


# -- 6. spec-1 gap: subdivision invariance of the risk-averse cost ---------------

class _StubField:
    """Per-metre mu and sigma attached to physical street stretches."""

    def __init__(self, net, mu, sd):
        self.net, self.mu, self.sd = net, mu, sd

    def _key(self, i):
        e = self.net.edges[i]
        return min(self.net.nodes[e.u].x, self.net.nodes[e.v].x)

    def edge_risk(self, i):
        return self.mu(self._key(i))

    def edge_std(self, i):
        return self.sd(self._key(i))

    def edge_cost_risk(self, i, kappa):
        return self.edge_risk(i) + kappa * self.edge_std(i)


def test_risk_averse_cost_is_subdivision_invariant():
    """cost(e) = L(1 + lambda(mu + kappa sigma)): splitting a street into
    pieces that carry the same mu and sigma must not change the route cost."""
    lam, kappa = lambda_from_alpha(0.6), 1.5
    assert edge_cost(400.0, 0.3 + kappa * 0.1, lam) == pytest.approx(
        2 * edge_cost(200.0, 0.3 + kappa * 0.1, lam))

    def build(split):
        net = RoadNetwork()
        xs = [0.0, 200.0, 300.0, 400.0] if split else [0.0, 200.0, 400.0]
        for i, x in enumerate(xs):
            net.add_node(Node(f"p{i}", x=x, y=0.0))
        for i in range(len(xs) - 1):
            net.add_edge(f"p{i}", f"p{i+1}")
        return net, f"p{len(xs) - 1}"

    def mu(x):
        return 0.2 if x < 200 else 0.6

    def sd(x):
        return 0.05 if x < 200 else 0.2

    whole, t1 = build(False)
    split, t2 = build(True)
    a = dijkstra(whole, _StubField(whole, mu, sd), "p0", t1, alpha=0.6, kappa_sigma=kappa)
    b = dijkstra(split, _StubField(split, mu, sd), "p0", t2, alpha=0.6, kappa_sigma=kappa)
    assert a.cost == pytest.approx(b.cost) and a.length_m == pytest.approx(b.length_m)
