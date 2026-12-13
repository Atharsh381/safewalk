#!/usr/bin/env python3
"""
Tests for the real-world geography layer.

The live endpoints (Overpass, Nominatim, Kaggle) are not reachable from CI or
from a marker's laptop, and they change independently of this code. So every
test here runs against FIXTURES: a hand-built OSMnx-shaped graph carrying the
pathologies real extracts contain, a preloaded geocode cache, and synthetic
crime CSVs. What is tested is the CONVERSION and the LOGIC, which is where the
bugs actually are; the network calls themselves are thin wrappers.

    python tests/test_geo.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx

from pedsafe.config import RiskConfig, RoutingConfig
from pedsafe.geo.cameras import (
    CameraDeployment, assign_videos_to_cameras, place_cameras_at_intersections,
)
from pedsafe.geo.city import City
from pedsafe.geo.crime_data import (
    _parse_timestamp, attach_historical, incidents_to_sensors,
    is_historical_sensor, load_incidents_csv, map_category, mapping_report,
)
from pedsafe.geo.geocode import BENGALURU_LANDMARKS, GeocodeError, Geocoder, default_geocoder
from pedsafe.geo.osm import demo_network_at, osm_graph_to_network
from pedsafe.network.graph import Node, RoadNetwork
from pedsafe.risk.scoring import build_risk_field
from pedsafe.routing.recommender import recommend

NOW = 1_787_000_000.0
LAT0, LNG0 = 12.9352, 77.6245  # Koramangala, Bengaluru

_passed, _failed = 0, []


def test(fn):
    global _passed
    try:
        fn()
        _passed += 1
        print(f"  PASS  {fn.__name__}")
    except Exception as exc:
        _failed.append(fn.__name__)
        print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    return fn


test.__test__ = False  # a decorator, not a test: stop pytest collecting it


def osm_fixture(rows=6, cols=6, pathologies=True):
    """An OSMnx-shaped MultiDiGraph over real Bengaluru coordinates."""
    g = nx.MultiDiGraph()
    g.graph["crs"] = "epsg:4326"
    ids = {}
    for r in range(rows):
        for c in range(cols):
            nid = 1000 + r * 100 + c
            ids[(r, c)] = nid
            g.add_node(nid, y=LAT0 + r * 0.0015, x=LNG0 + c * 0.0015)

    def link(a, b, length):
        g.add_edge(a, b, length=length)
        g.add_edge(b, a, length=length)  # OSM stores both directions

    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                link(ids[(r, c)], ids[(r, c + 1)], 165.0)
            if r + 1 < rows:
                link(ids[(r, c)], ids[(r + 1, c)], 167.0)

    if pathologies:
        g.add_edge(ids[(0, 0)], ids[(0, 1)], length=900.0)   # parallel service road
        g.add_edge(ids[(1, 1)], ids[(1, 1)], length=30.0)    # self-loop (roundabout)
        g.add_node(9001, y=LAT0 + 0.05, x=LNG0 + 0.05)       # stranded fragment
        g.add_node(9002, y=LAT0 + 0.051, x=LNG0 + 0.051)
        link(9001, 9002, 120.0)
    return g, ids


# ---------------------------------------------------------------------------
# OSM conversion
# ---------------------------------------------------------------------------


@test
def test_osm_preserves_true_coordinates():
    """Real lat/lng must survive verbatim -- never round-tripped through a projection."""
    g, ids = osm_fixture()
    net = osm_graph_to_network(g, verbose=False)
    n = net.nodes[str(ids[(0, 0)])]
    assert n.lat == LAT0 and n.lng == LNG0, (n.lat, n.lng)
    assert net.is_real


@test
def test_osm_collapses_parallel_edges_to_shortest():
    """A road and its service lane are one choice for a pedestrian, not two."""
    g, ids = osm_fixture()
    net = osm_graph_to_network(g, verbose=False)
    e = net.edge_between(str(ids[(0, 0)]), str(ids[(0, 1)]))
    assert e is not None and e.length_m == 165.0, e


@test
def test_osm_drops_self_loops():
    g, ids = osm_fixture()
    net = osm_graph_to_network(g, verbose=False)
    assert net.edge_between(str(ids[(1, 1)]), str(ids[(1, 1)])) is None


@test
def test_osm_removes_stranded_fragments():
    """Boundary-clipped fragments must go, or routing fails unpredictably."""
    g, _ = osm_fixture()
    net = osm_graph_to_network(g, verbose=False)
    assert "9001" not in net.nodes and "9002" not in net.nodes
    assert net.is_connected()


@test
def test_osm_directed_pairs_become_one_undirected_edge():
    g, ids = osm_fixture(rows=4, cols=4, pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    assert len(net.edges) == 24, len(net.edges)  # 4x4 grid: 12 horizontal + 12 vertical


@test
def test_osm_projection_is_metric():
    """0.0015 deg of latitude must come out as ~166 m, not 0.0015."""
    g, ids = osm_fixture(pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    d = net.nodes[str(ids[(0, 0)])].distance_to(net.nodes[str(ids[(1, 0)])])
    assert 150 < d < 185, d


@test
def test_osm_zero_length_edge_rejected():
    g = nx.MultiDiGraph(); g.graph["crs"] = "epsg:4326"
    for i, (la, lo) in enumerate([(LAT0, LNG0), (LAT0 + .002, LNG0),
                                  (LAT0 + .002, LNG0 + .002)]):
        g.add_node(i, y=la, x=lo)
    g.add_edge(0, 1, length=200.0)
    g.add_edge(1, 2, length=200.0)
    g.add_edge(0, 2, length=0.0)
    net = osm_graph_to_network(g, verbose=False)
    assert net.edge_between("0", "2") is None
    assert net.is_connected()


@test
def test_osm_empty_graph_raises():
    try:
        osm_graph_to_network(nx.MultiDiGraph(), verbose=False)
        raise AssertionError("should have raised")
    except ValueError:
        pass


@test
def test_network_json_round_trip_keeps_real_coords():
    g, _ = osm_fixture()
    net = osm_graph_to_network(g, verbose=False)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "n.json"
        net.save(p)
        back = RoadNetwork.load(p)
    assert back.is_real
    for nid, n in net.nodes.items():
        assert back.nodes[nid].lat == n.lat and back.nodes[nid].lng == n.lng


@test
def test_demo_network_is_flagged_as_synthetic():
    """A demo must never be mistakable for surveyed geography."""
    net = demo_network_at(LAT0, LNG0, radius_m=600, verbose=False)
    assert net.is_real and net.synthetic_streets
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "n.json"
        net.save(p)
        assert RoadNetwork.load(p).synthetic_streets


# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------


@test
def test_geocoder_cache_hit_needs_no_network():
    with tempfile.TemporaryDirectory() as d:
        g = default_geocoder(Path(d) / "gc.json")
        r = g.geocode("Cubbon Park")
        assert (r.lat, r.lng) == BENGALURU_LANDMARKS["Cubbon Park"]


@test
def test_geocoder_normalises_whitespace_and_case():
    with tempfile.TemporaryDirectory() as d:
        g = default_geocoder(Path(d) / "gc.json")
        a = g.geocode("Cubbon Park")
        b = g.geocode("   cubbon    PARK ")
        assert (a.lat, a.lng) == (b.lat, b.lng)


@test
def test_typed_coordinates_resolve_without_the_network():
    """Manual lat,lng entry must not depend on Nominatim being reachable."""
    with tempfile.TemporaryDirectory() as d:
        g = Geocoder(cache_path=Path(d) / "gc.json")
        for text in ("12.9716, 77.5946", "12.9716 77.5946", "  12.9716/77.5946  "):
            r = g.geocode(text)
            assert r.source == "coordinates", text
            assert abs(r.lat - 12.9716) < 1e-9 and abs(r.lng - 77.5946) < 1e-9, text
        # Nothing was written to the cache: there was nothing to remember.
        assert not (Path(d) / "gc.json").exists() or g._cache == {}


@test
def test_typed_coordinates_outside_the_area_are_refused():
    with tempfile.TemporaryDirectory() as d:
        g = Geocoder(cache_path=Path(d) / "gc.json")
        try:
            g.geocode("28.6139, 77.2090")  # Delhi
        except GeocodeError:
            pass
        else:
            raise AssertionError("routed to a coordinate outside the study area")


@test
def test_place_names_are_not_mistaken_for_coordinates():
    """The coordinate fast-path must not swallow ordinary text."""
    from pedsafe.geo.geocode import _parse_latlng

    assert _parse_latlng("12.9716, 77.5946") == (12.9716, 77.5946)
    assert _parse_latlng("Cubbon Park") is None
    assert _parse_latlng("100 Feet Road") is None
    assert _parse_latlng("Koramangala 5th Block") is None
    assert _parse_latlng("999, 999") is None  # out of range, not a coordinate


@test
def test_geocoder_rejects_results_outside_the_study_area():
    """A plausible result in the wrong city is worse than an honest failure."""
    with tempfile.TemporaryDirectory() as d:
        g = Geocoder(cache_path=Path(d) / "gc.json")
        assert g._within_viewbox(12.97, 77.59)      # Bengaluru
        assert not g._within_viewbox(9.93, 76.26)   # Kochi
        assert not g._within_viewbox(28.61, 77.20)  # Delhi


@test
def test_geocoder_prefers_a_building_over_the_whole_city():
    with tempfile.TemporaryDirectory() as d:
        g = Geocoder(cache_path=Path(d) / "gc.json")
        rows = [
            {"category": "boundary", "type": "administrative", "importance": 0.95,
             "lat": "12.97", "lon": "77.59", "display_name": "Bengaluru"},
            {"category": "shop", "type": "mall", "importance": 0.31,
             "lat": "12.93", "lon": "77.61", "display_name": "Forum Mall"},
        ]
        assert g._pick_best(rows)["display_name"] == "Forum Mall"


@test
def test_geocoder_survives_a_corrupt_cache():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "gc.json"
        p.write_text("{ this is not json")
        assert Geocoder(cache_path=p)._cache == {}


@test
def test_geocoder_empty_query_raises():
    with tempfile.TemporaryDirectory() as d:
        g = Geocoder(cache_path=Path(d) / "gc.json")
        try:
            g.geocode("   ")
            raise AssertionError("should have raised")
        except GeocodeError:
            pass


# ---------------------------------------------------------------------------
# Crime data
# ---------------------------------------------------------------------------


@test
def test_category_mapping_covers_common_wordings():
    # AGGRAVATED ASSAULT, CRIMINAL DAMAGE, and Burglary/Housebreaking now map
    # to their closest remaining class (Abuse / Stealing / Stealing) since
    # Assault, Vandalism, and Burglary were removed from the taxonomy.
    # HOMICIDE has no remaining equivalent and falls through to the
    # UNMAPPED_CLASS default (Robbery), same as a genuinely unrecognised
    # wording would.
    cases = {
        "THEFT": "Stealing", "ARMED ROBBERY": "Robbery",
        "AGGRAVATED ASSAULT": "Abuse", "CRIMINAL DAMAGE": "Stealing",
        "chain snatching": "Robbery", "rash driving": "RoadAccidents",
        "Violence and sexual offences": "Abuse", "HOMICIDE": "Robbery",
        "Burglary/Housebreaking": "Stealing", "shoplifting": "Shoplifting",
    }
    for raw, expected in cases.items():
        assert map_category(raw) == expected, (raw, map_category(raw))


@test
def test_unmapped_category_is_not_silently_dropped():
    assert map_category("SOMETHING NOBODY HAS SEEN") == "Robbery"
    rows = mapping_report(["THEFT", "THEFT", "WEIRD"])
    assert rows[0][2] == 2 and any(r[0] == "WEIRD" for r in rows)


@test
def test_timestamp_parsing_handles_every_common_format():
    ref = datetime(2024, 3, 15, tzinfo=timezone.utc).timestamp()
    for value in ["2024-03-15", "2024-03-15T00:00:00", "15/03/2024", "03/15/2024"]:
        assert abs(_parse_timestamp(value) - ref) < 1, value
    # seconds and milliseconds must both work
    assert abs(_parse_timestamp(1710537240) - 1710537240) < 1
    assert abs(_parse_timestamp(1710537240000) - 1710537240) < 1


@test
def test_csv_loader_rejects_bad_rows_rather_than_guessing():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.csv"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["latitude", "longitude", "date", "category"])
            w.writeheader()
            w.writerow({"latitude": LAT0, "longitude": LNG0, "date": "2026-08-01", "category": "theft"})
            w.writerow({"latitude": "", "longitude": LNG0, "date": "2026-08-01", "category": "theft"})
            w.writerow({"latitude": "0", "longitude": "0", "date": "2026-08-01", "category": "theft"})
            w.writerow({"latitude": "999", "longitude": LNG0, "date": "2026-08-01", "category": "theft"})
            w.writerow({"latitude": LAT0, "longitude": LNG0, "date": "nonsense", "category": "theft"})
        rows = load_incidents_csv(p, verbose=False)
    assert len(rows) == 1, len(rows)


@test
def test_csv_loader_names_the_missing_column():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.csv"
        p.write_text("a,b\n1,2\n")
        try:
            load_incidents_csv(p, verbose=False)
            raise AssertionError("should have raised")
        except KeyError as exc:
            assert "latitude" in str(exc)


@test
def test_historical_incidents_become_flagged_virtual_sensors():
    """Recorded crime and observed crime are different claims; never blurred."""
    g, _ = osm_fixture(rows=8, cols=8, pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    from pedsafe.geo.crime_data import CrimeIncident

    incidents = [
        CrimeIncident(lat=LAT0 + 0.001 * (i % 5), lng=LNG0 + 0.001 * (i % 4),
                      timestamp=NOW - i * 3600, category="robbery",
                      mapped_class="Robbery", source="test")
        for i in range(120)
    ]
    dets = attach_historical(net, incidents, cell_size_m=150.0, verbose=False)
    assert net.cameras and all(is_historical_sensor(c) for c in net.cameras)
    assert all(d.video.startswith("HISTORICAL") for d in dets)
    # every sensor must carry an exposure row, or its risk is a raw count
    exposure = [d for d in dets if d.crime_type == "Normal"]
    assert len(exposure) == len(net.cameras)


@test
def test_incidents_outside_the_area_are_ignored():
    g, _ = osm_fixture(rows=5, cols=5, pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    from pedsafe.geo.crime_data import CrimeIncident

    far = [CrimeIncident(lat=13.9, lng=78.9, timestamp=NOW, category="theft",
                         mapped_class="Stealing", source="t")]
    cams, dets = incidents_to_sensors(far, net, verbose=False)
    assert cams == [] and dets == []


# ---------------------------------------------------------------------------
# Cameras and deployment
# ---------------------------------------------------------------------------


@test
def test_cameras_get_real_coordinates_and_stay_separated():
    g, _ = osm_fixture(rows=10, cols=10, pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    cams = place_cameras_at_intersections(net, n_cameras=8, min_separation_m=200,
                                          verbose=False)
    assert len(cams) == 8
    assert all(c.has_real_coords for c in cams)
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            assert math.hypot(a.x - b.x, a.y - b.y) >= 199, "separation violated"


@test
def test_deployment_records_the_assumption_and_round_trips():
    g, _ = osm_fixture(rows=8, cols=8, pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    cams = place_cameras_at_intersections(net, n_cameras=5, verbose=False)
    dep = assign_videos_to_cameras(cams, [f"v{i}.mp4" for i in range(20)],
                                   area_label="test area")
    assert dep.n_videos == 20
    assert "ASSIGNED" in dep.note and "not measured" in dep.note
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "dep.json"
        dep.save(p)
        back = CameraDeployment.load(p)
    assert back.n_videos == 20 and back.assignments == dep.assignments


@test
def test_clustered_assignment_concentrates_footage():
    """Crime concentrates in a few places; the option to model that must work."""
    g, _ = osm_fixture(rows=8, cols=8, pathologies=False)
    net = osm_graph_to_network(g, verbose=False)
    cams = place_cameras_at_intersections(net, n_cameras=10, verbose=False)
    vids = [f"v{i}.mp4" for i in range(200)]
    rr = assign_videos_to_cameras(cams, vids, strategy="round_robin")
    cl = assign_videos_to_cameras(cams, vids, strategy="clustered")
    spread_rr = max(len(v) for v in rr.assignments.values())
    spread_cl = max(len(v) for v in cl.assignments.values())
    assert spread_cl > spread_rr * 1.5, (spread_rr, spread_cl)


# ---------------------------------------------------------------------------
# The City bundle, end to end
# ---------------------------------------------------------------------------


@test
def test_city_round_trips_and_routes_on_real_coordinates():
    net = demo_network_at(LAT0, LNG0, radius_m=800, verbose=False)
    cams = place_cameras_at_intersections(net, n_cameras=10, verbose=False)
    for c in cams:
        net.add_camera(c)
    from pedsafe.risk.simulate import simulate_detections

    dets = simulate_detections(net, days=14, seed=3, now=NOW)
    from pedsafe.config import Config

    city = City(network=net, detections=dets, config=Config(), label="test",
                reference_time=NOW, simulated=True)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "city.json"
        city.save(p)
        back = City.load(p)
    assert back.label == "test" and back.simulated
    assert len(back.detections) == len(dets)
    assert back.network.is_real

    nid, snap = back.nearest_node_to_latlng(LAT0, LNG0)
    assert snap < 200, snap
    nodes = sorted(back.network.nodes)
    rec = recommend(back.network, back.risk, nodes[0], nodes[-1], RoutingConfig())
    poly = back.route_polyline(rec.route.nodes)
    assert len(poly) == len(rec.route.nodes)
    assert all(12.8 < p["lat"] < 13.1 and 77.4 < p["lng"] < 77.8 for p in poly)


@test
def test_city_evidence_summary_never_overstates():
    net = demo_network_at(LAT0, LNG0, radius_m=500, verbose=False)
    from pedsafe.config import Config

    city = City(network=net, detections=[], config=Config(), simulated=True)
    ev = city.evidence_summary()
    assert ev["simulated"] is True
    assert ev["is_real_geography"] is False   # streets are generated
    assert ev["synthetic_streets"] is True
    assert "SIMULATED" in " ".join(ev["sources"])


@test
def test_snap_distance_is_reported_for_far_away_points():
    """A point outside the network must be flagged, not silently snapped."""
    net = demo_network_at(LAT0, LNG0, radius_m=500, verbose=False)
    from pedsafe.config import Config

    city = City(network=net, detections=[], config=Config())
    _nid, snap = city.nearest_node_to_latlng(LAT0 + 0.3, LNG0 + 0.3)
    assert snap > 10_000, snap


def main() -> int:
    print("pedsafe geo tests (fixtures only — no network access needed)\n")
    total = _passed + len(_failed)
    print(f"\n{_passed}/{total} passed")
    if _failed:
        print("FAILED: " + ", ".join(_failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
