"""
Real pedestrian road networks from OpenStreetMap.

This replaces the synthetic grid with actual surveyed streets: real geometry,
real lengths, real coordinates. OpenStreetMap is the right source — it is free,
needs no API key or billing account, has excellent coverage of Indian cities,
and its `highway=footway|residential|...` tagging distinguishes walkable ways
from motorways, which matters when the whole point is routing a pedestrian.

--------------------------------------------------------------------------
WHY FETCH AND CONVERT ARE SEPARATE FUNCTIONS
--------------------------------------------------------------------------
`fetch_osm_graph` talks to the network. `osm_graph_to_network` is pure: graph
in, RoadNetwork out. Splitting them is not tidiness, it is testability — the
conversion is where the bugs live (coordinate systems, multi-edges, one-way
handling, disconnected fragments), and it can be tested exhaustively against
fixtures with no network at all. The fetch is a thin, well-understood call.

--------------------------------------------------------------------------
THE FOUR THINGS THAT GO WRONG, AND HOW EACH IS HANDLED
--------------------------------------------------------------------------
1. OSM gives a MultiDiGraph; we need an undirected simple graph.
   Streets appear as two directed edges, and parallel ways (a road and its
   service lane) appear as multi-edges between the same pair of nodes. Left
   alone this inflates the graph and lets Dijkstra "choose" between identical
   duplicates. We collapse to undirected and keep the SHORTEST parallel edge,
   because for a pedestrian two ways between the same corners are one choice.

2. One-way restrictions do not apply to pedestrians.
   A one-way street is one-way for cars. People walk both directions on the
   pavement. Using the driving graph would forbid perfectly normal walking
   routes, so we request `network_type="walk"`, which OSMnx already returns
   as bidirectional.

3. Degrees are not metres.
   Every calculation downstream (risk kernels, edge lengths, Dijkstra) needs a
   flat metric space. We project to UTM so x/y are metres, while keeping each
   node's true lat/lng for the map. Doing risk maths in degrees would stretch
   distances by latitude and silently corrupt every result.

4. The extract is usually disconnected.
   Any bounded extract clips streets at its boundary, stranding fragments.
   Routing into a stranded fragment fails with a confusing "no path". We keep
   the largest connected component and report how much was discarded, rather
   than shipping a graph that fails unpredictably.

--------------------------------------------------------------------------
CACHING
--------------------------------------------------------------------------
Overpass is a free, shared, rate-limited service run on donated hardware.
Re-downloading the same city on every run is slow for you and rude to them.
Every fetch is cached to disk by a hash of its query, so the network is hit
once. Commit the cache file and your results become reproducible by anyone,
including a marker with no internet.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..network.graph import Camera, Node, RoadNetwork, _repair_connectivity

DEFAULT_CACHE_DIR = Path("data/cache/osm")

#: Walkable-but-unpleasant ways. Kept (they are legally walkable) but flagged,
#: so a future refinement could penalise them the way risk is penalised.
_UNPLEASANT_HIGHWAYS = {"trunk", "primary", "motorway_link", "trunk_link"}


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------


def _cache_key(**kwargs) -> str:
    blob = json.dumps(kwargs, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def fetch_osm_graph(
    place: Optional[str] = None,
    point: Optional[Tuple[float, float]] = None,
    radius_m: float = 2000.0,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    network_type: str = "walk",
    simplify: bool = True,
):
    """Download a walking network from OpenStreetMap. Returns an OSMnx graph.

    Exactly one of `place`, `point` or `bbox` must be given.

    place   : "Koramangala, Bengaluru, India" -- resolved by Nominatim.
              Convenient, but depends on the place having a mapped boundary
              polygon, and the result is whatever OSM considers that area.
    point   : (lat, lng) with `radius_m`. The most PREDICTABLE option, and the
              one to prefer: you get exactly the disc you asked for, whatever
              the administrative boundaries happen to be.
    bbox    : (north, south, east, west) in degrees.

    Requires `pip install osmnx`.
    """
    try:
        import osmnx as ox  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "osmnx is required to download real road networks.\n"
            "  pip install osmnx\n"
            "It pulls in geopandas/shapely, so it is not a core dependency of "
            "pedsafe -- the synthetic network and everything downstream work "
            "without it."
        ) from exc

    given = sum(x is not None for x in (place, point, bbox))
    if given != 1:
        raise ValueError(
            "Pass exactly one of place=, point= or bbox= "
            f"(got {given}). They are alternative ways to say the same thing."
        )

    if place is not None:
        return ox.graph_from_place(
            place, network_type=network_type, simplify=simplify
        )
    if point is not None:
        return ox.graph_from_point(
            point, dist=radius_m, network_type=network_type, simplify=simplify
        )
    return _graph_from_bbox(ox, bbox, network_type, simplify)


def _graph_from_bbox(ox, bbox, network_type: str, simplify: bool):
    """OSMnx changed its bbox signature at 2.0; support both."""
    north, south, east, west = bbox
    try:  # OSMnx >= 2.0 takes a (left, bottom, right, top) tuple
        return ox.graph_from_bbox(
            bbox=(west, south, east, north),
            network_type=network_type,
            simplify=simplify,
        )
    except TypeError:  # OSMnx 1.x took four keyword arguments
        return ox.graph_from_bbox(
            north=north, south=south, east=east, west=west,
            network_type=network_type, simplify=simplify,
        )


# ---------------------------------------------------------------------------
# Conversion -- the part worth testing
# ---------------------------------------------------------------------------


def osm_graph_to_network(
    g,
    keep_largest_component: bool = True,
    verbose: bool = True,
) -> RoadNetwork:
    """Convert an OSMnx graph into a pedsafe RoadNetwork.

    Pure function: no network access, no disk. Everything that can go wrong in
    this file goes wrong here, so this is what the fixture tests exercise.
    """
    try:
        import networkx as nx  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("networkx is required (it ships with osmnx)") from exc

    if g.number_of_nodes() == 0:
        raise ValueError(
            "OpenStreetMap returned an empty graph. The area probably has no "
            "mapped walkable ways -- try a larger radius or a different point."
        )

    # -- 1. keep the largest connected component --------------------------
    n_before = g.number_of_nodes()
    if keep_largest_component:
        undirected = g.to_undirected()
        components = sorted(nx.connected_components(undirected), key=len, reverse=True)
        if len(components) > 1:
            g = g.subgraph(components[0]).copy()
            dropped = n_before - g.number_of_nodes()
            if verbose:
                print(
                    f"  discarded {dropped} node(s) in {len(components) - 1} "
                    f"stranded fragment(s) ({dropped / n_before:.1%} of the "
                    f"extract) -- these are streets clipped by the boundary"
                )

    # -- 2. true lat/lng, captured before any projection -------------------
    latlng: Dict[str, Tuple[float, float]] = {}
    for nid, data in g.nodes(data=True):
        lat = data.get("lat", data.get("y"))
        lng = data.get("lon", data.get("lng", data.get("x")))
        if lat is None or lng is None:
            continue
        latlng[str(nid)] = (float(lat), float(lng))

    if not latlng:
        raise ValueError(
            "No node in the graph carries coordinates. Expected 'y'/'x' "
            "(OSMnx convention: y=latitude, x=longitude) or 'lat'/'lon'."
        )

    # -- 3. project to metres ---------------------------------------------
    xy = _project_to_metres(g, latlng)

    # -- 4. build the network ---------------------------------------------
    ref_lat = sum(v[0] for v in latlng.values()) / len(latlng)
    ref_lng = sum(v[1] for v in latlng.values()) / len(latlng)
    net = RoadNetwork(origin_lat=ref_lat, origin_lng=ref_lng)

    for nid in g.nodes():
        key = str(nid)
        if key not in latlng or key not in xy:
            continue
        lat, lng = latlng[key]
        x, y = xy[key]
        net.add_node(Node(id=key, x=x, y=y, lat=lat, lng=lng))

    # -- 5. collapse multi/directed edges to the shortest undirected one ---
    best: Dict[Tuple[str, str], float] = {}
    for u, v, data in g.edges(data=True):
        a, b = str(u), str(v)
        if a == b or a not in net.nodes or b not in net.nodes:
            continue  # self-loops (roundabouts) carry no routing information
        key = (a, b) if a <= b else (b, a)
        length = data.get("length")
        if length is None:
            length = net.nodes[a].distance_to(net.nodes[b])
        length = float(length)
        if length <= 0:
            continue
        if key not in best or length < best[key]:
            best[key] = length

    for (a, b), length in best.items():
        net.add_edge(a, b, length)

    if not net.edges:
        raise ValueError("The converted network has no edges.")

    # A component can still appear after edge filtering; stitch rather than fail.
    if not net.is_connected():
        _repair_connectivity(net)

    if verbose:
        print(f"  {net.summary()}")
    return net


def _project_to_metres(
    g, latlng: Dict[str, Tuple[float, float]]
) -> Dict[str, Tuple[float, float]]:
    """Get x/y in metres for every node.

    Prefers coordinates OSMnx already projected (accurate UTM). Falls back to a
    local equirectangular projection about the centroid, which over a city-scale
    extract differs from UTM by centimetres -- far below the precision anything
    downstream needs, and it removes a hard dependency on pyproj.
    """
    # Did the caller hand us an already-projected graph?
    crs = g.graph.get("crs")
    projected = crs is not None and "4326" not in str(crs)
    if projected:
        out: Dict[str, Tuple[float, float]] = {}
        for nid, data in g.nodes(data=True):
            if "x" in data and "y" in data:
                out[str(nid)] = (float(data["x"]), float(data["y"]))
        if len(out) == len(latlng):
            return out

    lat0 = sum(v[0] for v in latlng.values()) / len(latlng)
    lng0 = sum(v[1] for v in latlng.values()) / len(latlng)
    m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2 * math.radians(lat0))
    m_per_deg_lng = 111_412.84 * math.cos(math.radians(lat0)) - 93.5 * math.cos(
        3 * math.radians(lat0)
    )
    return {
        nid: ((lng - lng0) * m_per_deg_lng, (lat - lat0) * m_per_deg_lat)
        for nid, (lat, lng) in latlng.items()
    }


# ---------------------------------------------------------------------------
# The cached front door
# ---------------------------------------------------------------------------


def load_city(
    place: Optional[str] = None,
    point: Optional[Tuple[float, float]] = None,
    radius_m: float = 2000.0,
    bbox: Optional[Tuple[float, float, float, float]] = None,
    network_type: str = "walk",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    verbose: bool = True,
) -> RoadNetwork:
    """Real road network for an area, downloading only when not already cached.

    The cache is a plain RoadNetwork JSON, so it can be committed to the repo
    and loaded by anyone with no internet and no osmnx installed.
    """
    cache_dir = Path(cache_dir)
    key = _cache_key(
        place=place, point=point, radius_m=radius_m,
        bbox=bbox, network_type=network_type,
    )
    cache_path = cache_dir / f"city_{key}.json"

    if cache_path.exists() and not refresh:
        if verbose:
            print(f"  loaded from cache: {cache_path}")
        return RoadNetwork.load(cache_path)

    if verbose:
        target = place or (f"{point} r={radius_m:.0f}m" if point else bbox)
        print(f"  downloading {network_type} network for {target} ...")

    g = fetch_osm_graph(
        place=place, point=point, radius_m=radius_m,
        bbox=bbox, network_type=network_type,
    )
    net = osm_graph_to_network(g, verbose=verbose)

    cache_dir.mkdir(parents=True, exist_ok=True)
    net.save(cache_path)
    if verbose:
        print(f"  cached to {cache_path}")
    return net


# ---------------------------------------------------------------------------
# Named study areas
# ---------------------------------------------------------------------------

#: Pre-defined Bengaluru areas, so the pipeline runs with one flag and the
#: report can name a real place. Coordinates are the recognised centre of each
#: locality. Radius is chosen to give a few thousand walkable segments -- big
#: enough for genuinely different routes, small enough to download quickly.
BENGALURU_AREAS: Dict[str, dict] = {
    "koramangala": {
        "point": (12.9352, 77.6245),
        "radius_m": 2000.0,
        "label": "Koramangala, Bengaluru",
    },
    "indiranagar": {
        "point": (12.9784, 77.6408),
        "radius_m": 2000.0,
        "label": "Indiranagar, Bengaluru",
    },
    "mg_road": {
        "point": (12.9757, 77.6069),
        "radius_m": 1800.0,
        "label": "MG Road / Central Bengaluru",
    },
    "whitefield": {
        "point": (12.9698, 77.7500),
        "radius_m": 2500.0,
        "label": "Whitefield, Bengaluru",
    },
    "jayanagar": {
        "point": (12.9250, 77.5938),
        "radius_m": 2000.0,
        "label": "Jayanagar, Bengaluru",
    },
    "electronic_city": {
        "point": (12.8452, 77.6602),
        "radius_m": 2500.0,
        "label": "Electronic City, Bengaluru",
    },
    "central_bengaluru": {
        "point": (12.9716, 77.5946),
        "radius_m": 3500.0,
        "label": "Central Bengaluru (wide)",
    },
}


def load_area(
    name: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    verbose: bool = True,
) -> RoadNetwork:
    """Load one of the named study areas by key."""
    if name not in BENGALURU_AREAS:
        raise KeyError(
            f"Unknown area '{name}'. Available: {sorted(BENGALURU_AREAS)}. "
            "Or call load_city(point=(lat, lng), radius_m=...) directly."
        )
    spec = BENGALURU_AREAS[name]
    if verbose:
        print(f"Area: {spec['label']}")
    return load_city(
        point=spec["point"], radius_m=spec["radius_m"],
        cache_dir=cache_dir, refresh=refresh, verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Offline demo network
# ---------------------------------------------------------------------------


def demo_network_at(
    lat: float,
    lng: float,
    radius_m: float = 1200.0,
    spacing_m: float = 110.0,
    seed: int = 7,
    verbose: bool = True,
) -> RoadNetwork:
    """A PROCEDURAL street network stamped with real coordinates.

    Why this exists: OpenStreetMap downloads need internet and take a minute.
    This builds a plausible street grid centred on a real point, with real
    latitude and longitude on every node, so the API, the map frontend and the
    whole routing stack can be exercised offline in under a second.

    IT IS NOT REAL GEOGRAPHY. The coordinates are real numbers in the right
    place on Earth, and the map will render them over the correct part of
    Bengaluru, but the streets themselves are generated, not surveyed. The
    network is flagged `synthetic_streets=True` and every surface that shows it
    says so.

    Use it to develop and demo. Use `load_area(...)` for anything you report.
    """
    from ..config import NetworkConfig
    from ..network.graph import build_virtual_network

    n_cells = max(6, int((2 * radius_m) / spacing_m))
    cfg = NetworkConfig(
        grid_rows=n_cells, grid_cols=n_cells, spacing_m=spacing_m,
        jitter_m=spacing_m * 0.22, edge_dropout=0.12,
        n_diagonals=max(4, n_cells // 3), n_cameras=0,
        origin_lat=lat, origin_lng=lng, seed=seed,
    )
    net = build_virtual_network(cfg)

    # Recentre so the requested point is the middle of the map, then stamp
    # every node with the true coordinate that position corresponds to.
    min_x, min_y, max_x, max_y = net.bounds()
    cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
    for node in net.nodes.values():
        node.x -= cx
        node.y -= cy
        node.lat, node.lng = net.to_latlng(node.x, node.y)

    net.synthetic_streets = True
    if verbose:
        print(
            f"  DEMO network at ({lat:.4f}, {lng:.4f}): {len(net.nodes)} nodes, "
            f"{len(net.edges)} segments — real coordinates, GENERATED streets"
        )
    return net
