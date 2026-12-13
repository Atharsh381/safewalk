"""
Placing cameras at real coordinates, and assigning video to them.

--------------------------------------------------------------------------
THE ONE ASSUMPTION THIS PROJECT CANNOT ENGINEER AWAY
--------------------------------------------------------------------------
UCF-Crime videos carry no location. There is no field, no metadata, no paper
supplement that says where clip `Assault028_x264.mp4` was filmed. So the link
between "this camera at 12.9352 N, 77.6245 E" and "this video" is ASSIGNED by
you, not measured.

Everything else in the pipeline is real: real streets, real coordinates, a real
model, real inference, real detections, real routing. This one edge of the
graph is a stated assumption, and the correct way to handle it is to make it
explicit, reproducible and auditable rather than to hide it.

That is what `CameraDeployment` does. It records exactly which videos were
assigned to which camera, saves that to disk alongside the results, and prints
a banner saying so. When an examiner asks "how did you know that assault
happened in Koramangala?", the answer is: "we did not — we deployed the model
across a real street network and assigned held-out test footage to each camera
position; here is the assignment file." That is a defensible experimental
design. Claiming the videos were filmed there would not be.

--------------------------------------------------------------------------
WHERE CAMERAS GO
--------------------------------------------------------------------------
Two modes:

  "file"          Real surveyed camera positions from a CSV you supply. Use
                  this if you can obtain actual CCTV locations (some city
                  authorities publish them). Then camera POSITIONS are real
                  too, and only the video assignment remains assumed.

  "intersections" Cameras at the busiest real intersections in the network,
                  chosen by node degree. Real coordinates, plausible
                  positions, not surveyed. This mirrors how CCTV is actually
                  deployed -- at junctions, transport hubs and commercial
                  streets -- and is the sensible default when no camera
                  registry is available.
"""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..network.graph import Camera, RoadNetwork


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def place_cameras_at_intersections(
    network: RoadNetwork,
    n_cameras: int = 40,
    seed: int = 7,
    min_separation_m: float = 250.0,
    name_prefix: str = "cam",
    verbose: bool = True,
) -> List[Camera]:
    """Put cameras at the busiest real intersections, well spread out.

    Two competing pressures, both handled:

      * Bias toward high-degree junctions, because that is where real CCTV
        goes and where pedestrians actually are.
      * Enforce a minimum separation, because sampling by degree alone
        clusters every camera in the one dense block and leaves the rest of
        the map unobserved. Coverage matters more than optimality here: an
        unobserved street gets the unknown-area prior, and a map that is 90%
        prior tells you nothing.
    """
    rng = random.Random(seed)
    candidates = sorted(
        network.nodes.values(),
        key=lambda n: (-network.degree(n.id), n.id),
    )
    # Take a generous pool of well-connected nodes, then thin by distance.
    pool = candidates[: max(n_cameras * 12, 200)]
    rng.shuffle(pool)
    pool.sort(key=lambda n: -network.degree(n.id))

    chosen: List = []
    for node in pool:
        if len(chosen) >= n_cameras:
            break
        if any(
            math.hypot(node.x - c.x, node.y - c.y) < min_separation_m for c in chosen
        ):
            continue
        chosen.append(node)

    # If separation was too strict to reach the target, relax rather than fail.
    if len(chosen) < n_cameras:
        for node in pool:
            if len(chosen) >= n_cameras:
                break
            if node.id not in {c.id for c in chosen}:
                chosen.append(node)

    cameras: List[Camera] = []
    for i, node in enumerate(chosen[:n_cameras]):
        lat, lng = network.node_latlng(node.id)
        cameras.append(
            Camera(
                id=f"{name_prefix}_{i + 1:03d}",
                x=node.x, y=node.y, lat=lat, lng=lng,
                name=f"Junction {node.id}",
                node_id=node.id,
            )
        )
    if verbose:
        seps = [
            min(
                math.hypot(a.x - b.x, a.y - b.y)
                for b in cameras if b.id != a.id
            )
            for a in cameras
        ] if len(cameras) > 1 else [0.0]
        print(
            f"  placed {len(cameras)} cameras at real intersections "
            f"(nearest-neighbour separation: min {min(seps):.0f} m, "
            f"median {sorted(seps)[len(seps) // 2]:.0f} m)"
        )
    return cameras


def load_cameras_csv(
    path: str | Path,
    network: RoadNetwork,
    lat_col: str = "lat",
    lng_col: str = "lng",
    name_col: str = "name",
    id_col: Optional[str] = "id",
    max_snap_m: float = 200.0,
    verbose: bool = True,
) -> List[Camera]:
    """Load real surveyed camera positions and snap each to a street.

    Cameras that are further than `max_snap_m` from any street in the extract
    are rejected, not snapped. A camera 3 km outside the study area silently
    dragged onto its nearest edge would inject phantom risk into a street it
    has never seen.
    """
    path = Path(path)
    m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2 * math.radians(network.origin_lat))
    m_per_deg_lng = 111_412.84 * math.cos(
        math.radians(network.origin_lat)
    ) - 93.5 * math.cos(3 * math.radians(network.origin_lat))

    cameras: List[Camera] = []
    rejected = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f)):
            try:
                lat, lng = float(row[lat_col]), float(row[lng_col])
            except (KeyError, TypeError, ValueError):
                rejected += 1
                continue
            x = (lng - network.origin_lng) * m_per_deg_lng
            y = (lat - network.origin_lat) * m_per_deg_lat
            nid = network.nearest_node(x, y)
            node = network.nodes[nid]
            if math.hypot(node.x - x, node.y - y) > max_snap_m:
                rejected += 1
                continue
            cameras.append(
                Camera(
                    id=str(row.get(id_col) or f"cam_{i + 1:03d}"),
                    x=x, y=y, lat=lat, lng=lng,
                    name=row.get(name_col) or f"Camera {i + 1}",
                    node_id=nid,
                )
            )
    if verbose:
        print(f"  loaded {len(cameras)} real camera positions from {path.name}")
        if rejected:
            print(f"  rejected {rejected} (bad coordinates, or >{max_snap_m:.0f} m from any street)")
    return cameras


# ---------------------------------------------------------------------------
# The deployment record -- the auditable assumption
# ---------------------------------------------------------------------------


@dataclass
class CameraDeployment:
    """Which real camera position each video was assigned to, and why.

    Saved next to every result so the assumption travels with the numbers.
    """

    placement_mode: str
    #: camera_id -> list of video paths assigned to it
    assignments: Dict[str, List[str]] = field(default_factory=dict)
    area_label: str = ""
    note: str = (
        "UCF-Crime videos carry no geographic metadata. The mapping from video "
        "to camera position recorded here was ASSIGNED for this experiment, "
        "not measured. Camera POSITIONS are real coordinates on a real street "
        "network; the footage attributed to each is held-out test video."
    )

    @property
    def n_videos(self) -> int:
        return sum(len(v) for v in self.assignments.values())

    def to_dict(self) -> dict:
        return {
            "placement_mode": self.placement_mode,
            "area_label": self.area_label,
            "note": self.note,
            "n_cameras": len(self.assignments),
            "n_videos": self.n_videos,
            "assignments": self.assignments,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CameraDeployment":
        d = json.loads(Path(path).read_text())
        return cls(
            placement_mode=d.get("placement_mode", "unknown"),
            assignments=d.get("assignments", {}),
            area_label=d.get("area_label", ""),
            note=d.get("note", ""),
        )

    def banner(self) -> str:
        return (
            "STATED ASSUMPTION — video-to-camera assignment\n"
            + "-" * 62 + "\n"
            + f"  {self.n_videos} video(s) assigned across {len(self.assignments)} "
              f"real camera position(s)\n"
            + f"  area: {self.area_label or 'unspecified'}\n"
            + f"  mode: {self.placement_mode}\n"
            + "  " + self.note.replace(". ", ".\n  ")
        )


def assign_videos_to_cameras(
    cameras: Sequence[Camera],
    video_paths: Sequence[str],
    seed: int = 21,
    strategy: str = "round_robin",
    area_label: str = "",
    placement_mode: str = "intersections",
) -> CameraDeployment:
    """Assign held-out videos across camera positions.

    strategy
        "round_robin" -- every camera gets a near-equal share. Gives even
                         coverage, which is what you want when demonstrating
                         that the system works everywhere.
        "clustered"   -- a minority of cameras get most of the footage,
                         reproducing the real-world fact that crime
                         concentrates in a few micro-places. Produces a more
                         realistic, more sharply varying risk surface.
    """
    if not cameras:
        raise ValueError("No cameras to assign to")
    rng = random.Random(seed)
    videos = list(video_paths)
    rng.shuffle(videos)

    assignments: Dict[str, List[str]] = {c.id: [] for c in cameras}

    if strategy == "round_robin":
        for i, v in enumerate(videos):
            assignments[cameras[i % len(cameras)].id].append(v)
    elif strategy == "clustered":
        # Zipf-ish weights: camera k gets weight 1/(k+1).
        weights = [1.0 / (i + 1) for i in range(len(cameras))]
        total = sum(weights)
        for v in videos:
            pick = rng.uniform(0, total)
            acc = 0.0
            for cam, w in zip(cameras, weights):
                acc += w
                if acc >= pick:
                    assignments[cam.id].append(v)
                    break
    else:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Expected 'round_robin' or 'clustered'."
        )

    return CameraDeployment(
        placement_mode=placement_mode,
        assignments=assignments,
        area_label=area_label,
    )


def deploy(
    network: RoadNetwork,
    n_cameras: int = 40,
    camera_csv: Optional[str | Path] = None,
    seed: int = 7,
    verbose: bool = True,
) -> List[Camera]:
    """Place cameras on a real network and register them, in place."""
    if camera_csv:
        cameras = load_cameras_csv(camera_csv, network, verbose=verbose)
        mode = "file"
    else:
        cameras = place_cameras_at_intersections(
            network, n_cameras=n_cameras, seed=seed, verbose=verbose
        )
        mode = "intersections"

    for cam in cameras:
        if cam.id not in network.cameras:
            network.add_camera(cam)
    if verbose:
        print(f"  placement mode: {mode}")
    return cameras
