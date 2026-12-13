"""Tests for the Oct 2026 additions: hotspot-range suggestions, nearby help,
and the anomaly gate. City-based tests are skipped without the Bengaluru bundle."""

import json
import math
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BUNDLE = ROOT / "data" / "cities" / "bengaluru.json"

from pedsafe.api import safety  # noqa: E402
from pedsafe.detection.anomaly_gate import load_anomaly_scores, regate, window_score  # noqa: E402
from pedsafe.detection.infer import detection_from_probs  # noqa: E402

FAKE_OSM = {"elements": [
    {"type": "node", "id": 1, "lat": 12.9800, "lon": 77.5900,
     "tags": {"amenity": "hospital", "name": "Far Hospital", "emergency": "yes", "phone": "+91 80 1234 5678"}},
    {"type": "way", "id": 2, "center": {"lat": 12.9765, "lon": 77.5930},
     "tags": {"amenity": "police", "name": "Near Police Station"}},
    {"type": "node", "id": 3, "lat": 12.9770, "lon": 77.5935,
     "tags": {"emergency": "fire_extinguisher"}},
    {"type": "node", "id": 4, "lat": 12.97, "lon": 77.59, "tags": {"amenity": "cafe"}},
]}


# ---------------------------------------------------------------- nearby help

def test_overpass_query_asks_for_every_facility_kind():
    q = safety.overpass_query(12.97, 77.59, 2000)
    for k, v in safety.FACILITY_TAGS:
        assert f'["{k}"="{v}"]' in q
    assert "around:2000" in q and "out center" in q


def test_nearby_parses_sorts_and_caches(tmp_path):
    calls = []

    def fake(url, query):
        calls.append(query)
        return FAKE_OSM

    cache = tmp_path / "nearby.json"
    r = safety.nearby_help(12.9763, 77.5929, 3000, cache, fetch=fake)
    kinds = [c["kind"] for c in r["closest"]]
    assert set(kinds) == {"hospital", "police", "fire_extinguisher"}  # cafe dropped
    assert [c["distance_m"] for c in r["closest"]] == sorted(c["distance_m"] for c in r["closest"])
    hosp = r["by_kind"]["hospital"][0]
    assert hosp["emergency"] is True and hosp["phone"].startswith("+91")
    assert r["by_kind"]["police"][0]["lat"] == pytest.approx(12.9765)  # way centre used
    # Second call is served from the disk cache.
    r2 = safety.nearby_help(12.9763, 77.5929, 3000, cache, fetch=fake)
    assert r2["source"] == "cache" and len(calls) == 1


def test_nearby_failure_raises_runtime_error(tmp_path):
    def boom(url, query):
        raise OSError("no route to host")

    with pytest.raises(RuntimeError, match="OpenStreetMap lookup failed"):
        safety.nearby_help(1.0, 2.0, 1000, tmp_path / "c.json", fetch=boom)


# ---------------------------------------------------------------- anomaly gate

PROBS_FALSE_ALARM = {"RoadAccidents": 0.70, "Robbery": 0.05, "Normal": 0.25}


def test_default_rule_is_unchanged():
    d = detection_from_probs("c", 0.0, PROBS_FALSE_ALARM, threshold=0.6)
    assert d.crime_type == "RoadAccidents" and d.confidence == pytest.approx(0.70)


def test_gate_suppresses_a_classifier_false_alarm():
    d = detection_from_probs("c", 0.0, PROBS_FALSE_ALARM, threshold=0.6,
                             anomaly_score=0.1, anomaly_threshold=0.5)
    assert not d.is_crime and d.probs == PROBS_FALSE_ALARM


def test_gate_keeps_class_and_scales_confidence():
    d = detection_from_probs("c", 0.0, {"Robbery": 0.30, "Fighting": 0.10, "Normal": 0.60},
                             threshold=0.6, anomaly_score=0.9, anomaly_threshold=0.5)
    # The classifier alone would say Normal; the anomaly detector says crime,
    # and the classifier picks which: Robbery, P(Robbery | crime) = 0.75.
    assert d.crime_type == "Robbery"
    assert d.confidence == pytest.approx(0.9 * 0.75)


def test_window_score_takes_max_of_overlapping_snippets():
    snips = [(0, 15, 0.1), (16, 31, 0.8), (32, 47, 0.2)]
    assert window_score(snips, 0, 16) == 0.1
    assert window_score(snips, 10, 16) == 0.8
    assert window_score(snips, 100, 16) is None


def test_regate_from_csv(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("video,start_frame,end_frame,score\nNormal_1,0,63,0.05\nRobbery_2,0,63,0.95\n")
    scores = load_anomaly_scores(csv)
    a = detection_from_probs("c", 0, PROBS_FALSE_ALARM, 0.6, clip_id="Normal_1_0000000", video="x/Normal_1.mp4")
    b = detection_from_probs("c", 0, {"Robbery": 0.4, "Normal": 0.6}, 0.6, clip_id="Robbery_2_0000000", video="x/Robbery_2.mp4")
    c = detection_from_probs("c", 0, {"Robbery": 0.9, "Normal": 0.1}, 0.6, clip_id="Other_0000000", video="x/Other.mp4")
    out, stats = regate([a, b, c], scores, clip_frames=64)
    assert [d.is_crime for d in out] == [False, True, True]  # c has no score: unchanged
    assert stats["gated"] == 2 and stats["no_score"] == 1
    assert stats["crime_before"] == 2 and stats["crime_after"] == 2


# ---------------------------------------------------------------- suggestions

@pytest.mark.skipif(not BUNDLE.exists(), reason="Bengaluru bundle not present")
def test_hotspot_range_suggestions_stay_in_range_and_pairs_differ():
    os.environ["PEDSAFE_CITY"] = str(BUNDLE)
    from fastapi.testclient import TestClient
    from pedsafe.api.server import app

    c = TestClient(app)
    r = c.get("/api/suggestions", params={"near_hotspots": "true", "range_m": 800}).json()
    hot = {h["id"]: h for h in c.get("/api/city").json()["cameras"] if h["risk"] > 0.25}
    assert r["places"], "expected some places inside the hotspot range"
    for p in r["places"]:
        h = hot[p["hotspot"]]
        assert safety.haversine_m(p["lat"], p["lng"], h["lat"], h["lng"]) <= 800 + 25
    approach = [p for p in r["places"] if p["kind"] == "approach"]
    assert len(approach) % 2 == 0 and approach
    a, b = approach[0], approach[1]
    route = c.post("/api/route", json={
        "source_latlng": {"lat": a["lat"], "lng": a["lng"]},
        "destination_latlng": {"lat": b["lat"], "lng": b["lng"]},
        "strategy": "detour_budget", "max_detour_pct": 30}).json()
    assert not route["same_route"]
    # The legacy list is still served without the flag.
    assert set(c.get("/api/suggestions").json()) == {"in_network", "other"}
