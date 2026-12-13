"""Tests for simulated-live and live-stream operation."""

from __future__ import annotations

import time

import numpy as np
import pytest

from pedsafe.config import Config
from pedsafe.geo.city import City
from pedsafe.live import LiveEngine, ReplaySource, VideoStreamSource, simulated_live
from pedsafe.network.graph import build_virtual_network
from pedsafe.risk.scoring import Detection
from pedsafe.risk.simulate import simulate_detections


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _dets(n=10, t0=0.0, dt=60.0, cam="c1", cls="Normal"):
    return [Detection(cam, t0 + i * dt, cls, 1.0, video="v.mp4") for i in range(n)]


def _city():
    net = build_virtual_network()
    dets = simulate_detections(net, days=1.0, clips_per_camera_per_day=24)
    return City(network=net, detections=dets, config=Config(),
                reference_time=max(d.timestamp for d in dets),
                has_model_detections=True)


# -- replay --------------------------------------------------------------

def test_replay_rebases_and_emits_in_order():
    src = ReplaySource(_dets(5, t0=500.0), sim_start=10_000.0, loop=False)
    assert src.poll(9_999.0) == []
    out = src.poll(10_000.0 + 125.0)
    assert [d.timestamp for d in out] == [10_000.0, 10_060.0, 10_120.0]
    assert all(d.video.startswith("REPLAY:") for d in out)
    assert len(src.poll(1e9)) == 2 and src.finished


def test_replay_loops_with_increasing_time():
    rows = [Detection("c1", i * 60.0, "Normal", 1.0, clip_id=f"k{i}", video="v")
            for i in range(3)]
    src = ReplaySource(rows, sim_start=0.0, loop=True, loop_gap_s=60.0)
    out = src.poll(src.span * 2 + 1)
    ts = [d.timestamp for d in out]
    assert ts == sorted(ts) and len(out) == 7  # 3 + 3 + first of loop 3
    assert len({d.clip_id for d in out}) == len(out)  # loops stay distinguishable


def test_replay_skips_historical_rows():
    rows = _dets(2) + [Detection("h", 0.0, "Robbery", 0.8, video="HISTORICAL:x")]
    src = ReplaySource(rows, sim_start=0.0, loop=False)
    assert all(d.camera_id != "h" for d in src.poll(1e9))


# -- engine --------------------------------------------------------------

def test_engine_starts_empty_and_fills_in():
    city = _city()
    clk = FakeClock()
    rec = list(city.detections)
    eng = LiveEngine(city, [], speed=60.0, wall_clock=clk, sim_start=0.0)
    eng.sources.append(ReplaySource(rec, sim_start=0.0, loop=False))
    assert city.detections == [] and eng.version == 1
    clk.t += 60.0  # one real minute = one simulated hour
    n = eng.step()
    eng._rebuild()
    assert n > 0 and len(city.detections) == n and eng.version == 2
    assert city.reference_time == pytest.approx(3600.0)


def test_rolling_window_drops_old_evidence():
    city = _city()
    clk = FakeClock()
    eng = LiveEngine(city, [ReplaySource(_dets(100, dt=600.0), 0.0, loop=False)],
                     speed=1.0, window_hours=1.0, wall_clock=clk, sim_start=0.0)
    clk.t += 100 * 600.0
    eng.step()
    ts = [d.timestamp for d in eng._window]
    assert ts and min(ts) >= eng.sim_now() - 3600.0


def test_pause_and_speed_keep_the_clock_continuous():
    city = _city()
    clk = FakeClock()
    eng = LiveEngine(city, [], speed=10.0, wall_clock=clk, sim_start=0.0)
    clk.t += 5
    assert eng.sim_now() == pytest.approx(50.0)
    eng.pause(); clk.t += 100
    assert eng.sim_now() == pytest.approx(50.0) and eng.step() == 0
    eng.set_speed(2.0)
    assert eng.sim_now() == pytest.approx(50.0)
    eng.resume(); clk.t += 5
    assert eng.sim_now() == pytest.approx(60.0)


def test_alerts_fire_once_when_camera_becomes_severe():
    city = _city()
    cam = sorted(city.network.cameras)[0]
    others = sorted(city.network.cameras)[1:5]
    rows = []
    for i in range(40):
        rows.append(Detection(cam, float(i), "Robbery", 0.95, video="v"))
        for o in others:
            rows.append(Detection(o, float(i), "Normal", 1.0, video="w"))
            if i % 10 == 0:
                rows.append(Detection(o, float(i), "Shoplifting", 0.6, video="w"))
    clk = FakeClock()
    eng = LiveEngine(city, [ReplaySource(rows, 0.0, loop=False)], speed=1.0,
                     wall_clock=clk, sim_start=0.0)
    clk.t += 100
    eng.step(); eng._rebuild(); eng._rebuild()
    evs = [e for e in eng.events_since(0) if e.get("camera_id") == cam]
    assert len(evs) == 1 and evs[0]["band"] in ("high", "severe")


def test_streams_require_real_time():
    with pytest.raises(ValueError):
        LiveEngine(_city(), [VideoStreamSource("x", "c", lambda f: {"Normal": 1.0})],
                   speed=60.0)


def test_simulated_live_factory_and_status():
    city = _city()
    eng = simulated_live(city, speed=120.0)
    st = eng.status()
    assert st["live"] and "SIMULATED" in st["banner"] and st["sources"][0]["name"] == "replay"


# -- real stream path, with a synthetic video and a dummy classifier -------------

def test_video_stream_source_classifies_sequential_frames(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(200):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    seen = []

    def classify(frames):
        seen.append(frames.shape)
        return {"Robbery": 0.9, "Normal": 0.1}

    src = VideoStreamSource(path, "cam1", classify, reconnect_s=60).start()
    deadline = time.time() + 10
    while src.n_windows < 3 and time.time() < deadline:
        time.sleep(0.05)
    src.close()
    dets = src.poll(0)
    assert src.n_windows >= 3 and len(dets) >= 3
    assert seen[0] == (16, 48, 64, 3)
    assert dets[0].crime_type == "Robbery" and dets[0].probs["Robbery"] == 0.9
    assert dets[0].video.startswith("STREAM:")


# -- API -----------------------------------------------------------------

def test_live_api_endpoints():
    from fastapi.testclient import TestClient

    from pedsafe.api import server

    saved = dict(server._state)
    city = _city()
    eng = simulated_live(city, speed=600.0, refresh_s=0.2)
    server.enable_live(eng.start())
    try:
        c = TestClient(server.app)
        time.sleep(1.0)
        st = c.get("/api/live/status").json()
        assert st["live"] and st["version"] >= 2
        assert c.get("/api/city").json()["live"]["live"]
        assert c.post("/api/live/control", json={"action": "pause"}).json()["paused"]
        r = c.post("/api/live/control", json={"action": "speed", "speed": 5})
        assert r.json()["speed"] == 5
        assert c.post("/api/live/control", json={"action": "speed"}).status_code == 422
        assert "events" in c.get("/api/live/events?since=0").json()
    finally:
        eng.stop()
        server._state.clear()
        server._state.update(saved)
