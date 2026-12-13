"""
The virtual pedestrian road network.

WHY A VIRTUAL NETWORK AND NOT REAL MAPS
---------------------------------------
The problem statement's flow is:

    UCF-Crime -> 3D-CNN -> crime probability -> risk score
              -> virtual road network -> Dijkstra -> safer route

The network is "virtual" for a good reason. UCF-Crime videos have no
geographic coordinates -- they are surveillance clips from unknown places.
There is no ground truth linking clip #482 to a real street corner. Inventing
one and drawing it on Google Maps would be dressing up a fiction as fact.

A synthetic-but-realistic street graph is the honest alternative: it is
explicitly a simulation, it costs nothing, it needs no API key or billing
account, and it is fully reproducible from a seed. Every routing property we
care about -- alternative paths, detour cost, risk concentration -- is present.

The graph is deliberately built behind a small interface (nodes with
coordinates, edges with lengths). Swapping in a real OpenStreetMap graph later
means writing one new loader that produces the same object; nothing downstream
changes. That extension is sketched in `from_osmnx`.

GRAPH MODEL
-----------
* Node   = a street intersection, with (x, y) in metres from a local origin.
* Edge   = a walkable street segment, undirected, with a true Euclidean length.
* Camera = a surveillance camera mounted at (or near) a node.

Coordinates are metres, not degrees. Working in metres keeps every distance
calculation a plain Euclidean subtraction, and metres are what the risk kernel
and the router actually need. Latitude/longitude is derived only for display.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..config import NetworkConfig

# Metres per degree of latitude. Constant enough for a city-scale map.
_M_PER_DEG_LAT = 110_574.0


@dataclass
class Node:
    """A street intersection.

    Carries BOTH coordinate systems, deliberately:

      * (x, y) in metres -- what every calculation uses. Risk kernels,
        edge lengths and Dijkstra all need a flat metric space where
        subtracting two coordinates gives a distance in metres. Doing that
        arithmetic on degrees is wrong: a degree of longitude is 111 km at
        the equator and 0 km at the pole, so distances would be silently
        distorted by latitude.

      * (lat, lng) -- what the outside world uses. Real OpenStreetMap data
        arrives in degrees and the map frontend needs degrees to draw
        anything, so the true values are kept rather than round-tripped
        through an approximate projection.

    For a synthetic network lat/lng is None and is derived from the origin on
    demand. For a real city both are populated and the true value always wins.
    """

    id: str
    x: float  # metres east of the projection origin
    y: float  # metres north of the projection origin
    lat: Optional[float] = None  # true latitude, when known
    lng: Optional[float] = None  # true longitude, when known

    def distance_to(self, other: "Node") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    @property
    def has_real_coords(self) -> bool:
        return self.lat is not None and self.lng is not None


@dataclass
class Edge:
    """An undirected walkable segment between two nodes."""

    u: str
    v: str
    length_m: float

    @property
    def key(self) -> Tuple[str, str]:
        """Canonical (order-independent) identity for this edge."""
        return (self.u, self.v) if self.u <= self.v else (self.v, self.u)


@dataclass
class Camera:
    id: str
    x: float
    y: float
    name: str
    node_id: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None

    @property
    def has_real_coords(self) -> bool:
        return self.lat is not None and self.lng is not None


@dataclass
class RoadNetwork:
    """An undirected, weighted pedestrian street graph."""

    nodes: Dict[str, Node] = field(default_factory=dict)
    edges: List[Edge] = field(default_factory=list)
    cameras: Dict[str, Camera] = field(default_factory=dict)
    origin_lat: float = 0.0
    origin_lng: float = 0.0
    #: True when nodes carry real coordinates but the STREETS were generated
    #: rather than surveyed (see geo.osm.demo_network_at). Surfaced in the UI
    #: so a demo can never be mistaken for real geography.
    synthetic_streets: bool = False

    # Adjacency: node_id -> list of (neighbour_id, edge_index)
    _adj: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict, repr=False)

    # -- construction -------------------------------------------------------

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"Duplicate node id: {node.id}")
        self.nodes[node.id] = node
        self._adj.setdefault(node.id, [])

    def add_edge(self, u: str, v: str, length_m: Optional[float] = None) -> None:
        if u not in self.nodes or v not in self.nodes:
            raise KeyError(f"Edge {u}-{v} references an unknown node")
        if u == v:
            raise ValueError(f"Self-loop at {u}")
        if self.has_edge(u, v):
            return  # idempotent: adding the same street twice is a no-op
        if length_m is None:
            length_m = self.nodes[u].distance_to(self.nodes[v])
        idx = len(self.edges)
        self.edges.append(Edge(u=u, v=v, length_m=length_m))
        self._adj[u].append((v, idx))
        self._adj[v].append((u, idx))

    def add_camera(self, camera: Camera) -> None:
        if camera.id in self.cameras:
            raise ValueError(f"Duplicate camera id: {camera.id}")
        self.cameras[camera.id] = camera

    # -- queries ------------------------------------------------------------

    def has_edge(self, u: str, v: str) -> bool:
        return any(n == v for n, _ in self._adj.get(u, []))

    def neighbours(self, node_id: str) -> List[Tuple[str, int]]:
        """(neighbour_id, edge_index) pairs. This is Dijkstra's inner loop."""
        return self._adj.get(node_id, [])

    def degree(self, node_id: str) -> int:
        return len(self._adj.get(node_id, []))

    def edge_between(self, u: str, v: str) -> Optional[Edge]:
        for n, idx in self._adj.get(u, []):
            if n == v:
                return self.edges[idx]
        return None

    def edge_index_between(self, u: str, v: str) -> Optional[int]:
        for n, idx in self._adj.get(u, []):
            if n == v:
                return idx
        return None

    def edge_midpoint(self, edge: Edge) -> Tuple[float, float]:
        a, b = self.nodes[edge.u], self.nodes[edge.v]
        return ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)

    def nearest_node(self, x: float, y: float) -> str:
        """Snap an arbitrary point to the closest intersection."""
        if not self.nodes:
            raise ValueError("Network has no nodes")
        return min(
            self.nodes.values(), key=lambda n: (n.x - x) ** 2 + (n.y - y) ** 2
        ).id

    def bounds(self) -> Tuple[float, float, float, float]:
        """(min_x, min_y, max_x, max_y) over all nodes."""
        xs = [n.x for n in self.nodes.values()]
        ys = [n.y for n in self.nodes.values()]
        return min(xs), min(ys), max(xs), max(ys)

    def total_length_m(self) -> float:
        return sum(e.length_m for e in self.edges)

    def is_connected(self) -> bool:
        """True if every node is reachable from every other node.

        A disconnected graph is a silent killer: routing between components
        fails with a confusing 'no path' rather than an obvious error, so we
        check at build time.
        """
        if not self.nodes:
            return True
        start = next(iter(self.nodes))
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nbr, _ in self._adj[cur]:
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        return len(seen) == len(self.nodes)

    def components(self) -> List[List[str]]:
        """All connected components, largest first."""
        seen: set = set()
        out: List[List[str]] = []
        for start in self.nodes:
            if start in seen:
                continue
            comp = [start]
            seen.add(start)
            stack = [start]
            while stack:
                cur = stack.pop()
                for nbr, _ in self._adj[cur]:
                    if nbr not in seen:
                        seen.add(nbr)
                        comp.append(nbr)
                        stack.append(nbr)
            out.append(comp)
        out.sort(key=len, reverse=True)
        return out

    # -- geography ----------------------------------------------------------

    def to_latlng(self, x: float, y: float) -> Tuple[float, float]:
        """Local metres -> (lat, lng), for display on a real map.

        This is the APPROXIMATE fallback used by synthetic networks, based on
        an equirectangular expansion about the origin. It is accurate to well
        under a metre over a few kilometres, which is far better than a map
        pin needs, but it is an approximation.

        For a real network built from OpenStreetMap, prefer `node_latlng()`:
        those nodes carry their true surveyed coordinates and should never be
        round-tripped through this.
        """
        lat = self.origin_lat + y / _M_PER_DEG_LAT
        m_per_deg_lng = _M_PER_DEG_LAT * math.cos(math.radians(self.origin_lat))
        lng = self.origin_lng + x / m_per_deg_lng
        return lat, lng

    def node_latlng(self, node_id: str) -> Tuple[float, float]:
        """(lat, lng) of a node: the true value when known, else projected."""
        n = self.nodes[node_id]
        if n.has_real_coords:
            return float(n.lat), float(n.lng)
        return self.to_latlng(n.x, n.y)

    def camera_latlng(self, camera_id: str) -> Tuple[float, float]:
        c = self.cameras[camera_id]
        if c.has_real_coords:
            return float(c.lat), float(c.lng)
        return self.to_latlng(c.x, c.y)

    @property
    def is_real(self) -> bool:
        """True when this network came from real surveyed geography."""
        return any(n.has_real_coords for n in self.nodes.values())

    def centre_latlng(self) -> Tuple[float, float]:
        """Centre of the network, for initialising a map viewport."""
        min_x, min_y, max_x, max_y = self.bounds()
        mid = self.nearest_node((min_x + max_x) / 2, (min_y + max_y) / 2)
        return self.node_latlng(mid)

    def latlng_bounds(self) -> Tuple[float, float, float, float]:
        """(south, west, north, east) for fitting a map to the network."""
        pts = [self.node_latlng(n) for n in self.nodes]
        lats = [p[0] for p in pts]
        lngs = [p[1] for p in pts]
        return min(lats), min(lngs), max(lats), max(lngs)

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "origin_lat": self.origin_lat,
            "origin_lng": self.origin_lng,
            "synthetic_streets": self.synthetic_streets,
            "nodes": [
                {"id": n.id, "x": n.x, "y": n.y, "lat": n.lat, "lng": n.lng}
                for n in self.nodes.values()
            ],
            "edges": [
                {"u": e.u, "v": e.v, "length_m": e.length_m} for e in self.edges
            ],
            "cameras": [
                {
                    "id": c.id,
                    "x": c.x,
                    "y": c.y,
                    "name": c.name,
                    "node_id": c.node_id,
                    "lat": c.lat,
                    "lng": c.lng,
                }
                for c in self.cameras.values()
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "RoadNetwork":
        net = cls(
            origin_lat=data.get("origin_lat", 0.0),
            origin_lng=data.get("origin_lng", 0.0),
            synthetic_streets=data.get("synthetic_streets", False),
        )
        for n in data["nodes"]:
            net.add_node(
                Node(id=n["id"], x=n["x"], y=n["y"],
                     lat=n.get("lat"), lng=n.get("lng"))
            )
        for e in data["edges"]:
            net.add_edge(e["u"], e["v"], e.get("length_m"))
        for c in data.get("cameras", []):
            net.add_camera(
                Camera(
                    id=c["id"], x=c["x"], y=c["y"], name=c["name"],
                    node_id=c.get("node_id"),
                    lat=c.get("lat"), lng=c.get("lng"),
                )
            )
        return net

    @classmethod
    def load(cls, path: str | Path) -> "RoadNetwork":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def summary(self) -> str:
        min_x, min_y, max_x, max_y = self.bounds()
        return (
            f"RoadNetwork: {len(self.nodes)} intersections, {len(self.edges)} street "
            f"segments, {len(self.cameras)} cameras\n"
            f"  extent      : {(max_x - min_x) / 1000:.2f} km x "
            f"{(max_y - min_y) / 1000:.2f} km\n"
            f"  street km   : {self.total_length_m() / 1000:.2f}\n"
            f"  mean degree : {2 * len(self.edges) / max(len(self.nodes), 1):.2f}\n"
            f"  connected   : {self.is_connected()}"
        )


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

# Street-name fragments, purely so cameras and routes read like a real place
# in the report instead of "node 47 to node 48".
_STREET_WORDS = [
    "Maple", "Oak", "Station", "Market", "Mill", "Canal", "Fort", "Temple",
    "Garden", "Bridge", "Hill", "Park", "Church", "River", "Cross", "Grand",
    "Union", "Willow", "Cedar", "Harbour", "Kings", "Queens", "Elm", "Ash",
    "North Gate", "South Gate", "Old Town", "Foundry", "Lantern", "Weaver",
]
_STREET_TYPES = ["Street", "Avenue", "Lane", "Crossing", "Square", "Junction"]


def build_virtual_network(cfg: Optional[NetworkConfig] = None) -> RoadNetwork:
    """Generate a reproducible, realistic-looking pedestrian street network.

    The recipe, and why each step exists:

    1. Lay down a regular grid          -- gives a connected base with many
                                           genuinely distinct routes between
                                           any two points. A tree or a random
                                           graph would not.
    2. Jitter every intersection        -- real cities are not graph paper.
                                           Jitter makes edge lengths vary, so
                                           the shortest path is not trivially
                                           the one with the fewest hops.
    3. Delete some segments             -- creates dead ends and forces the
                                           router to make real choices.
    4. Add a few long diagonals         -- arterial roads. These create the
                                           interesting tension the whole
                                           project is about: the fast road
                                           through the rough part of town
                                           versus the longer quiet way round.
    5. Repair connectivity              -- steps 3 can strand a node. We
                                           reconnect rather than silently ship
                                           a broken graph.
    6. Place cameras                    -- biased toward busy (high-degree)
                                           intersections, as real CCTV is.
    """
    cfg = cfg or NetworkConfig()
    rng = random.Random(cfg.seed)

    net = RoadNetwork(origin_lat=cfg.origin_lat, origin_lng=cfg.origin_lng)

    # -- 1 & 2: jittered grid ----------------------------------------------
    def nid(r: int, c: int) -> str:
        return f"N{r:02d}{c:02d}"

    for r in range(cfg.grid_rows):
        for c in range(cfg.grid_cols):
            x = c * cfg.spacing_m + rng.uniform(-cfg.jitter_m, cfg.jitter_m)
            y = r * cfg.spacing_m + rng.uniform(-cfg.jitter_m, cfg.jitter_m)
            net.add_node(Node(id=nid(r, c), x=x, y=y))

    candidate_edges: List[Tuple[str, str]] = []
    for r in range(cfg.grid_rows):
        for c in range(cfg.grid_cols):
            if c + 1 < cfg.grid_cols:
                candidate_edges.append((nid(r, c), nid(r, c + 1)))
            if r + 1 < cfg.grid_rows:
                candidate_edges.append((nid(r, c), nid(r + 1, c)))

    # -- 3: drop some segments ---------------------------------------------
    kept = [e for e in candidate_edges if rng.random() > cfg.edge_dropout]
    for u, v in kept:
        net.add_edge(u, v)

    # -- 4: arterial diagonals ---------------------------------------------
    for _ in range(cfg.n_diagonals):
        r = rng.randrange(cfg.grid_rows - 1)
        c = rng.randrange(cfg.grid_cols - 1)
        # A diagonal run of 2-4 blocks, giving a genuine shortcut.
        run = rng.randint(2, 4)
        for k in range(run):
            rr, cc = r + k, c + k
            if rr + 1 >= cfg.grid_rows or cc + 1 >= cfg.grid_cols:
                break
            net.add_edge(nid(rr, cc), nid(rr + 1, cc + 1))

    # -- 5: repair connectivity --------------------------------------------
    _repair_connectivity(net)

    # -- 6: cameras ---------------------------------------------------------
    _place_cameras(net, cfg, rng)

    if not net.is_connected():  # belt and braces
        raise RuntimeError("Generated network is disconnected after repair")

    return net


def _repair_connectivity(net: RoadNetwork) -> None:
    """Join any stranded components to the main one via the shortest link.

    Edge dropout can isolate a corner node or a small cluster. Rather than
    lowering the dropout rate (which would make the map boring) we stitch the
    pieces back together along the geometrically shortest available connection,
    which is exactly what a real street plan would do.
    """
    while True:
        comps = net.components()
        if len(comps) <= 1:
            return
        main, other = comps[0], comps[1]
        best: Optional[Tuple[float, str, str]] = None
        for a in other:
            na = net.nodes[a]
            for b in main:
                nb = net.nodes[b]
                d = (na.x - nb.x) ** 2 + (na.y - nb.y) ** 2
                if best is None or d < best[0]:
                    best = (d, a, b)
        assert best is not None
        _, a, b = best
        net.add_edge(a, b)


def _place_cameras(net: RoadNetwork, cfg: NetworkConfig, rng: random.Random) -> None:
    """Put cameras at intersections, biased toward busy ones.

    Real CCTV is not scattered uniformly: it clusters at junctions, transport
    hubs and commercial streets -- places with high connectivity. Sampling
    proportional to node degree reproduces that bias, which matters because it
    means some parts of the map are genuinely unobserved, and the risk model
    has to cope with that rather than pretending coverage is complete.
    """
    node_ids = list(net.nodes)
    n_cams = min(cfg.n_cameras, len(node_ids))

    if cfg.camera_placement == "degree_weighted":
        weights = [float(net.degree(n) ** 2) for n in node_ids]
    else:
        weights = [1.0] * len(node_ids)

    chosen: List[str] = []
    pool = list(zip(node_ids, weights))
    for _ in range(n_cams):
        total = sum(w for _, w in pool)
        if total <= 0:
            break
        pick = rng.uniform(0, total)
        acc = 0.0
        for i, (n, w) in enumerate(pool):
            acc += w
            if acc >= pick:
                chosen.append(n)
                pool.pop(i)
                break

    used_names: set = set()
    for i, node_id in enumerate(chosen):
        node = net.nodes[node_id]
        for _ in range(50):
            name = f"{rng.choice(_STREET_WORDS)} {rng.choice(_STREET_TYPES)}"
            if name not in used_names:
                break
        used_names.add(name)
        net.add_camera(
            Camera(
                id=f"cam_{i + 1:02d}",
                # Mounted a few metres off the exact intersection, as in reality.
                x=node.x + rng.uniform(-12, 12),
                y=node.y + rng.uniform(-12, 12),
                name=name,
                node_id=node_id,
            )
        )


def from_osmnx(place: str, network_type: str = "walk") -> RoadNetwork:  # pragma: no cover
    """EXTENSION: build the network from real OpenStreetMap walking paths.

    Not used by the default pipeline, and deliberately not a dependency. It is
    here to show that the virtual network is an interface, not a limitation:
    everything downstream (risk field, Dijkstra, explanation, rendering) works
    unchanged on a real city the moment you can supply real camera coordinates.

    Requires `pip install osmnx`. Free, no API key, no billing account.
    """
    try:
        import osmnx as ox  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "osmnx is not installed. Run `pip install osmnx` to use real maps."
        ) from exc

    g = ox.graph_from_place(place, network_type=network_type, simplify=True)
    g = ox.project_graph(g)  # project to metres (UTM)

    net = RoadNetwork()
    for osm_id, data in g.nodes(data=True):
        net.add_node(Node(id=str(osm_id), x=float(data["x"]), y=float(data["y"])))
    for u, v, data in g.edges(data=True):
        if str(u) == str(v):
            continue
        net.add_edge(str(u), str(v), float(data.get("length", 0.0)) or None)

    _repair_connectivity(net)
    return net


# ---------------------------------------------------------------------------
# Gap N5: walking-network distances from many sources
# ---------------------------------------------------------------------------


def bounded_dijkstra(
    network: RoadNetwork, source: str, cutoff_m: float, offset_m: float = 0.0
) -> Dict[str, float]:
    """Walking distance from `source` to every node within `cutoff_m`.

    `offset_m` is added at the source, e.g. the straight-line gap between a
    camera and the intersection it is snapped to. Plain length-weighted
    Dijkstra; the search stops expanding past the cutoff, so the cost per
    source is proportional to the size of its neighbourhood, not the city.
    """
    import heapq

    if source not in network.nodes:
        raise KeyError(f"Unknown node: {source}")
    dist: Dict[str, float] = {source: float(offset_m)}
    heap: List[Tuple[float, str]] = [(float(offset_m), source)]
    done: set = set()
    while heap:
        d, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        for nbr, ei in network.neighbours(node):
            nd = d + network.edges[ei].length_m
            if nd > cutoff_m or nd >= dist.get(nbr, float("inf")):
                continue
            dist[nbr] = nd
            heapq.heappush(heap, (nd, nbr))
    return dist


def multi_source_dijkstra(
    network: RoadNetwork,
    sources: Dict[str, Tuple[str, float]],
    cutoff_m: float = 500.0,
) -> Dict[str, Dict[str, float]]:
    """Per-source bounded walking distances.

    sources: key -> (node_id, offset_m). Returns key -> {node_id: metres}.
    Used by risk.network_field to replace the Euclidean kernel with a
    network-distance kernel: a camera across a river or a rail line with no
    crossing no longer "leaks" risk onto streets it cannot reach on foot.
    """
    return {
        key: bounded_dijkstra(network, node, cutoff_m, offset)
        for key, (node, offset) in sources.items()
    }
