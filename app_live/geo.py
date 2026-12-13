"""Small geometry helpers (metres, polylines, a grid index). No dependencies."""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

R = 6_371_000.0
LatLng = Tuple[float, float]


def haversine(a: LatLng, b: LatLng) -> float:
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(h)))


class Proj:
    """Equirectangular projection around a reference latitude (accurate to <0.1% over a city)."""

    def __init__(self, lat0: float, lng0: float):
        self.lat0, self.lng0 = lat0, lng0
        self.kx = math.cos(math.radians(lat0)) * math.pi * R / 180.0
        self.ky = math.pi * R / 180.0

    def xy(self, p: LatLng) -> Tuple[float, float]:
        return ((p[1] - self.lng0) * self.kx, (p[0] - self.lat0) * self.ky)

    def ll(self, x: float, y: float) -> LatLng:
        return (self.lat0 + y / self.ky, self.lng0 + x / self.kx)


def path_length(pts: Sequence[LatLng]) -> float:
    return sum(haversine(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def sample_path(pts: Sequence[LatLng], step: float = 20.0) -> List[Tuple[LatLng, float, float]]:
    """Points every `step` metres. Returns (point, distance_from_start, segment_length_represented)."""
    out: List[Tuple[LatLng, float, float]] = []
    if len(pts) < 2:
        return [(pts[0], 0.0, 0.0)] if pts else []
    total = 0.0
    carry = 0.0
    out.append((tuple(pts[0]), 0.0, step / 2))
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        d = haversine(a, b)
        if d == 0:
            continue
        pos = step - carry
        while pos <= d:
            f = pos / d
            out.append(((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), total + pos, step))
            pos += step
        carry = d - (pos - step)
        total += d
    out.append((tuple(pts[-1]), total, step / 2))
    return out


def seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(px - cx, py - cy)


class GridIndex:
    """Bucket items (points or segments in projected metres) into square cells for radius queries."""

    def __init__(self, cell: float = 50.0):
        self.cell = cell
        self.b: Dict[Tuple[int, int], list] = {}

    def _k(self, x: float, y: float) -> Tuple[int, int]:
        return (int(math.floor(x / self.cell)), int(math.floor(y / self.cell)))

    def add_point(self, x: float, y: float, item) -> None:
        self.b.setdefault(self._k(x, y), []).append((x, y, item))

    def add_segment(self, ax: float, ay: float, bx: float, by: float, item) -> None:
        n = max(1, int(math.hypot(bx - ax, by - ay) / self.cell) + 1)
        seen = set()
        for i in range(n + 1):
            k = self._k(ax + (bx - ax) * i / n, ay + (by - ay) * i / n)
            if k not in seen:
                seen.add(k)
                self.b.setdefault(k, []).append((ax, ay, bx, by, item))

    def near(self, x: float, y: float, r: float) -> Iterable:
        k0, k1 = self._k(x - r, y - r), self._k(x + r, y + r)
        for i in range(k0[0], k1[0] + 1):
            for j in range(k0[1], k1[1] + 1):
                yield from self.b.get((i, j), ())


def simplify(pts: Sequence[LatLng], tol_m: float = 15.0) -> List[LatLng]:
    """Douglas-Peucker in metres."""
    if len(pts) < 3:
        return list(pts)
    pr = Proj(pts[0][0], pts[0][1])
    xy = [pr.xy(p) for p in pts]
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        best, bi = 0.0, -1
        for k in range(i + 1, j):
            d = seg_dist(*xy[k], *xy[i], *xy[j])
            if d > best:
                best, bi = d, k
        if best > tol_m and bi > 0:
            keep[bi] = True
            stack += [(i, bi), (bi, j)]
    return [p for p, k in zip(pts, keep) if k]


def overlap_ratio(a: Sequence[LatLng], b: Sequence[LatLng], tol: float = 25.0) -> float:
    """Share of route a's length that lies within `tol` metres of route b."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    pr = Proj(a[0][0], a[0][1])
    g = GridIndex(60)
    bx = [pr.xy(p) for p in b]
    for i in range(len(bx) - 1):
        g.add_segment(*bx[i], *bx[i + 1], None)
    samp = sample_path(a, 25)
    hit = 0
    for p, _, _ in samp:
        x, y = pr.xy(p)
        if any(seg_dist(x, y, s[0], s[1], s[2], s[3]) <= tol for s in g.near(x, y, tol) if len(s) == 5):
            hit += 1
    return hit / max(1, len(samp))
