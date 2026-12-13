"""
Fallback walking router on the cached OpenStreetMap road network that ships with the project
(outputs/bengaluru_network.json: 18,285 real junctions, 25,172 real street segments around central
Bengaluru, r = 3.5 km). Used only when the online router cannot be reached; the API labels the result.
Edges are drawn as straight lines between junctions, so geometry is approximate.
"""
from __future__ import annotations

import heapq
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .geo import GridIndex, Proj, haversine

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "outputs" / "bengaluru_network.json"


class Graph:
    def __init__(self, path: Path = NETWORK):
        d = json.loads(path.read_text())
        self.ll: Dict[str, Tuple[float, float]] = {n["id"]: (n["lat"], n["lng"]) for n in d["nodes"]}
        self.adj: Dict[str, List[Tuple[str, float]]] = {}
        for e in d["edges"]:
            u, v, L = e["u"], e["v"], float(e["length_m"])
            if u in self.ll and v in self.ll:
                self.adj.setdefault(u, []).append((v, L))
                self.adj.setdefault(v, []).append((u, L))          # walking: both directions
        lats = [p[0] for p in self.ll.values()]; lngs = [p[1] for p in self.ll.values()]
        self.bbox = (min(lats), min(lngs), max(lats), max(lngs))
        self.proj = Proj(sum(lats) / len(lats), sum(lngs) / len(lngs))
        self.idx = GridIndex(150)
        for k, p in self.ll.items():
            if k in self.adj:
                self.idx.add_point(*self.proj.xy(p), k)

    def covers(self, p) -> bool:
        b = self.bbox
        return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]

    def snap(self, p, r: float = 400.0) -> Optional[Tuple[str, float]]:
        x, y = self.proj.xy(p)
        best, bk = r * r, None
        for qx, qy, k in self.idx.near(x, y, r):
            d = (qx - x) ** 2 + (qy - y) ** 2
            if d < best:
                best, bk = d, k
        return (bk, best ** 0.5) if bk else None

    def _dijkstra(self, s: str, t: str, penalty: Dict[Tuple[str, str], float]) -> Optional[List[str]]:
        dist = {s: 0.0}; prev: Dict[str, str] = {}; pq = [(0.0, s)]
        goal = self.ll[t]
        while pq:
            d, u = heapq.heappop(pq)
            if u == t:
                break
            if d > dist.get(u, 1e18):
                continue
            for v, L in self.adj.get(u, ()):
                nd = d + L * penalty.get((u, v), 1.0)
                if nd < dist.get(v, 1e18):
                    dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd, v))
        if t not in dist:
            return None
        path = [t]
        while path[-1] != s:
            path.append(prev[path[-1]])
        return path[::-1]

    def via(self, points) -> Optional[dict]:
        """Shortest walking path through the given waypoints (used for 'go around this spot' candidates)."""
        snaps = [self.snap(p) for p in points]
        if not all(snaps):
            return None
        nodes: List[str] = []
        for (u, _), (v, _) in zip(snaps, snaps[1:]):
            p = self._dijkstra(u, v, {}) if u != v else [u]
            if not p:
                return None
            nodes += p if not nodes else p[1:]
        coords = [tuple(points[0])] + [self.ll[n] for n in nodes] + [tuple(points[-1])]
        dist = sum(haversine(coords[i], coords[i + 1]) for i in range(len(coords) - 1))
        return {"coords": coords, "distance": dist, "duration": dist / 1.3, "steps": [], "offline": True}

    def routes(self, a, b, k: int = 4, risk=None) -> List[dict]:
        """k alternatives by the penalty method; with `risk` (a function x,y -> incident field) the first
        alternative is risk-weighted so a route around incident sites is always among the candidates."""
        sa, sb = self.snap(a), self.snap(b)
        if not sa or not sb:
            return []
        penalty: Dict[Tuple[str, str], float] = {}
        out, seen = [], set()
        if risk is not None:
            rp: Dict[Tuple[str, str], float] = {}
            for u, nbrs in self.adj.items():
                ux, uy = self.proj.xy(self.ll[u])
                for v, _ in nbrs:
                    vx, vy = self.proj.xy(self.ll[v])
                    rp[(u, v)] = 1 + 3.0 * risk((ux + vx) / 2, (uy + vy) / 2)
            p = self._dijkstra(sa[0], sb[0], rp)
            if p:
                coords = [tuple(a)] + [self.ll[n] for n in p] + [tuple(b)]
                dist = sum(haversine(coords[i], coords[i + 1]) for i in range(len(coords) - 1))
                out.append({"coords": coords, "distance": dist, "duration": dist / 1.3, "steps": [], "offline": True})
                seen.add(tuple(p))
        for _ in range(k + 2):
            p = self._dijkstra(sa[0], sb[0], penalty)
            if not p:
                break
            key = tuple(p)
            for u, v in zip(p, p[1:]):
                penalty[(u, v)] = penalty.get((u, v), 1.0) * 1.5
                penalty[(v, u)] = penalty.get((v, u), 1.0) * 1.5
            if key in seen:
                continue
            seen.add(key)
            coords = [tuple(a)] + [self.ll[n] for n in p] + [tuple(b)]
            dist = sum(haversine(coords[i], coords[i + 1]) for i in range(len(coords) - 1))
            out.append({"coords": coords, "distance": dist, "duration": dist / 1.3, "steps": [],
                        "offline": True})
            if len(out) >= k:
                break
        return out


@lru_cache(maxsize=1)
def graph() -> Optional[Graph]:
    try:
        return Graph()
    except Exception:
        return None
