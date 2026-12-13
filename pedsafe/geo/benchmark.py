"""
Semi-synthetic benchmark: real incidents + held-out UCF-Crime evidence.

Gap-analysis item N6 (research gap 5). The current evaluation is circular
(simulated detections scored against the simulator). This module builds an
evaluation in which:

  * WHERE / WHEN / WHAT comes from a real public incident dataset
    (Chicago, NYC, UK police -- loaded with geo.crime_data).
  * WHAT IT LOOKS LIKE comes from held-out UCF-Crime clips, via a ClipBank of
    probability vectors produced by running the trained classifier on the
    TEST split (never train/val).
  * The COUPLING between the two is simulated and declared: for each camera
    and time window, if a real incident of class k happened within the
    camera's radius, a held-out clip of class k is drawn; otherwise a Normal
    clip. The classifier's mistakes are real; the clip-incident link is not.

No video is ever assigned to a real location as if it had been filmed there,
and no incident location is invented. Consequence to state in the paper: the
benchmark measures sensitivity to classifier noise and network structure; it
does not prove that video improves safety in a real city.

Controls built in:
  * shuffle_evidence=True  -- camera ids of the evidence are permuted,
    destroying the spatial link (video evidence should then stop helping).
  * degrade_temperature>1  -- flattens the clip probabilities (weaker model).
  * label_noise in [0, 1)  -- replaces the incident class with a random crime
    class before drawing the clip (confused sensor).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..network.graph import Camera, RoadNetwork
from ..risk.scoring import Detection
from ..taxonomy import NORMAL_CLASS, severity_of
from .crime_data import CrimeIncident

SIMULATED_COUPLING_BANNER = (
    "SIMULATED COUPLING: incident locations/times/categories are REAL; the "
    "video evidence is held-out UCF-Crime footage matched to incidents BY "
    "CLASS ONLY. No clip was recorded at these locations. Results measure "
    "sensitivity to classifier noise and network structure, not real-world "
    "safety impact."
)


def project_latlng(network: RoadNetwork, lat: float, lng: float) -> Tuple[float, float]:
    """Same local projection as geo.crime_data.incidents_to_sensors."""
    o = network.origin_lat
    m_lat = 111_132.92 - 559.82 * math.cos(2 * math.radians(o))
    m_lng = 111_412.84 * math.cos(math.radians(o)) - 93.5 * math.cos(3 * math.radians(o))
    return ((lng - network.origin_lng) * m_lng, (lat - o) * m_lat)


# ---------------------------------------------------------------------------
# Clip bank
# ---------------------------------------------------------------------------


@dataclass
class ClipBank:
    """TRUE class -> list of (clip_id, predicted probability vector).

    Build it by running the calibrated classifier on the held-out TEST
    videos and recording each clip's probability vector with its true label.
    """

    entries: Dict[str, List[Tuple[str, Dict[str, float]]]]
    source_split: str = "test"

    def classes(self) -> List[str]:
        return sorted(self.entries)

    def draw(self, cls: str, rng: random.Random) -> Optional[Tuple[str, Dict[str, float]]]:
        pool = self.entries.get(cls)
        return rng.choice(pool) if pool else None

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"source_split": self.source_split,
                                 "entries": self.entries}))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ClipBank":
        d = json.loads(Path(path).read_text())
        ent = {k: [(c, p) for c, p in v] for k, v in d["entries"].items()}
        return cls(entries=ent, source_split=d.get("source_split", "unknown"))

    @classmethod
    def from_arrays(cls, probs: np.ndarray, labels: Sequence[int],
                    class_names: Sequence[str],
                    clip_ids: Optional[Sequence[str]] = None,
                    source_split: str = "test") -> "ClipBank":
        if source_split in ("train", "val", "validation"):
            raise ValueError("ClipBank must come from held-out TEST clips")
        ent: Dict[str, List[Tuple[str, Dict[str, float]]]] = {}
        for i, (row, y) in enumerate(zip(probs, labels)):
            cid = clip_ids[i] if clip_ids is not None else f"clip{i:06d}"
            ent.setdefault(class_names[int(y)], []).append(
                (cid, {n: float(p) for n, p in zip(class_names, row)}))
        return cls(entries=ent, source_split=source_split)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


@dataclass
class Benchmark:
    cameras: List[Camera]
    detections: List[Detection]
    fit_incidents: List[CrimeIncident]
    test_incidents: List[CrimeIncident]
    meta: Dict = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "BANNER": SIMULATED_COUPLING_BANNER,
            "meta": self.meta,
            "cameras": [{"id": c.id, "x": c.x, "y": c.y, "name": c.name,
                         "node_id": c.node_id} for c in self.cameras],
            "detections": [d.to_dict() for d in self.detections],
            "fit_incidents": [i.to_dict() for i in self.fit_incidents],
            "test_incidents": [i.to_dict() for i in self.test_incidents],
        }))
        return p


def place_cameras(network: RoadNetwork, fraction: float, seed: int,
                  min_degree: int = 3, prefix: str = "bm") -> List[Camera]:
    """Cameras at real intersections (degree >= min_degree when possible)."""
    rng = random.Random(seed)
    nodes = sorted(n for n in network.nodes if network.degree(n) >= min_degree)
    if not nodes:
        nodes = sorted(network.nodes)
    n = max(1, int(round(fraction * len(network.nodes))))
    chosen = rng.sample(nodes, min(n, len(nodes)))
    return [Camera(id=f"{prefix}_{i:04d}", x=network.nodes[nid].x,
                   y=network.nodes[nid].y, name=f"Benchmark camera at {nid}",
                   node_id=nid, lat=network.nodes[nid].lat,
                   lng=network.nodes[nid].lng)
            for i, nid in enumerate(chosen)]


def _degrade(probs: Dict[str, float], T: float) -> Dict[str, float]:
    if T == 1.0:
        return dict(probs)
    names = list(probs)
    z = np.log(np.clip(np.array([probs[n] for n in names]), 1e-12, 1)) / T
    z = np.exp(z - z.max())
    z /= z.sum()
    return {n: float(v) for n, v in zip(names, z)}


def build_benchmark(
    network: RoadNetwork,
    incidents: Sequence[CrimeIncident],
    clip_bank: ClipBank,
    t_start: float,
    t_split: float,
    t_end: float,
    camera_fraction: float = 0.03,
    radius_m: float = 60.0,
    window_hours: float = 6.0,
    seed: int = 0,
    shuffle_evidence: bool = False,
    degrade_temperature: float = 1.0,
    label_noise: float = 0.0,
    cameras: Optional[Sequence[Camera]] = None,
) -> Benchmark:
    """Evidence from [t_start, t_split); ground truth from [t_split, t_end).

    The time split is what keeps the evaluation honest: the risk model only
    ever sees evidence generated from EARLIER incidents and is scored on
    LATER, real ones.

    `cameras` (optional) fixes the camera layout instead of sampling one with
    place_cameras; used by the coverage-bias audit to compare placements on
    identical incidents. Default None keeps the original behaviour.
    """
    if not (t_start < t_split < t_end):
        raise ValueError("need t_start < t_split < t_end")
    if NORMAL_CLASS not in clip_bank.entries:
        raise ValueError("ClipBank needs Normal clips")
    rng = random.Random(seed)
    cams = (list(cameras) if cameras is not None
            else place_cameras(network, camera_fraction, seed))
    cam_xy = np.array([[c.x, c.y] for c in cams])

    fit = [i for i in incidents if t_start <= i.timestamp < t_split]
    test = [i for i in incidents if t_split <= i.timestamp < t_end]
    crime_classes = [c for c in clip_bank.classes() if c != NORMAL_CLASS]

    win = window_hours * 3600.0
    n_win = int(math.ceil((t_split - t_start) / win))
    # (camera index, window index) -> most severe incident class seen there
    hits: Dict[Tuple[int, int], str] = {}
    from scipy.spatial import cKDTree
    tree = cKDTree(cam_xy)
    for inc in fit:
        x, y = project_latlng(network, inc.lat, inc.lng)
        w = int((inc.timestamp - t_start) // win)
        for ci in tree.query_ball_point([x, y], radius_m):
            k = (ci, w)
            cur = hits.get(k)
            if cur is None or severity_of(inc.mapped_class) > severity_of(cur):
                hits[k] = inc.mapped_class

    dets: List[Detection] = []
    missing_class = 0
    for ci, cam in enumerate(cams):
        for w in range(n_win):
            cls = hits.get((ci, w), NORMAL_CLASS)
            if cls != NORMAL_CLASS and label_noise > 0 and rng.random() < label_noise:
                cls = rng.choice(crime_classes)
            drawn = clip_bank.draw(cls, rng)
            if drawn is None:  # no held-out clip of that class
                missing_class += 1
                drawn = clip_bank.draw(NORMAL_CLASS, rng)
            clip_id, probs = drawn
            probs = _degrade(probs, degrade_temperature)
            pred = max(probs, key=probs.get)
            dets.append(Detection(
                camera_id=cam.id, timestamp=t_start + (w + 0.5) * win,
                crime_type=pred, confidence=probs[pred], clip_id=clip_id,
                video="SIMULATED_COUPLING", probs=probs,
            ))

    if shuffle_evidence:
        ids = [c.id for c in cams]
        perm = ids[:]
        rng.shuffle(perm)
        remap = dict(zip(ids, perm))
        for d in dets:
            d.camera_id = remap[d.camera_id]

    meta = {
        "banner": SIMULATED_COUPLING_BANNER,
        "seed": seed, "camera_fraction": camera_fraction, "radius_m": radius_m,
        "window_hours": window_hours, "t_start": t_start, "t_split": t_split,
        "t_end": t_end, "n_cameras": len(cams), "n_fit_incidents": len(fit),
        "n_test_incidents": len(test), "n_windows_with_incident": len(hits),
        "windows_without_matching_clip_class": missing_class,
        "shuffle_evidence": shuffle_evidence,
        "degrade_temperature": degrade_temperature, "label_noise": label_noise,
        "clip_bank_split": clip_bank.source_split,
    }
    return Benchmark(cameras=cams, detections=dets, fit_incidents=fit,
                     test_incidents=test, meta=meta)


def attach_cameras(network: RoadNetwork, cams: Sequence[Camera]) -> None:
    """Add benchmark cameras to a network (skips ids already present)."""
    for c in cams:
        if c.id not in network.cameras:
            network.add_camera(c)


def unproject_xy(network: RoadNetwork, x: float, y: float) -> Tuple[float, float]:
    """Inverse of project_latlng: metres -> (lat, lng)."""
    o = network.origin_lat
    m_lat = 111_132.92 - 559.82 * math.cos(2 * math.radians(o))
    m_lng = 111_412.84 * math.cos(math.radians(o)) - 93.5 * math.cos(3 * math.radians(o))
    return (o + y / m_lat, network.origin_lng + x / m_lng)
