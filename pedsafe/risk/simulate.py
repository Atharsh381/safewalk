"""
Synthetic detection generator.

WHY THIS EXISTS, AND WHAT IT IS NOT
-----------------------------------
Training the 3D-CNN on UCF-Crime takes hours on a GPU and a dataset download
of tens of gigabytes. Everything downstream of the detector -- risk scoring,
the road network, Dijkstra, the explanation, the map -- is independent of how
the detections were produced. Blocking all of that on a training run would be
bad engineering: it would mean the routing logic went untested until the last
possible moment.

So this module fabricates a realistic stream of detections with the exact
shape the real detector emits. It lets the entire pipeline run, be tested, and
be demonstrated in seconds, and it makes the routing behaviour reproducible
from a seed while the detector is still training.

THIS IS A TEST FIXTURE, NOT A RESULT. Numbers produced from simulated
detections must never appear in the report as system performance. They
validate the plumbing, not the model. Every function here is named `simulate_*`
and every output carries `simulated=True` so the two can never be confused.

WHAT MAKES IT REALISTIC
-----------------------
Three properties of real urban crime are reproduced, because each one exercises
a different part of the risk engine:

  * Concentration -- crime is not uniform. A small number of micro-places
    account for a large share of incidents (the "law of crime concentration").
    A uniform sprinkle would produce a flat risk field and no routing choice
    worth making.
  * Specialisation -- a given corner has a characteristic problem: a nightlife
    junction sees fights and assaults, a retail strip sees shoplifting and
    stealing. This exercises the severity weighting, which is the whole reason
    the taxonomy has weights at all.
  * Recency spread -- events are spread over weeks, so the time-decay term is
    genuinely doing work rather than being a no-op on identical timestamps.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from ..network.graph import RoadNetwork
from ..taxonomy import NORMAL_CLASS
from .scoring import Detection

_SECONDS_PER_DAY = 86_400.0


@dataclass
class CameraProfile:
    """The character of one location, in terms of what happens there."""

    label: str
    #: crime type -> relative frequency at this location
    crime_mix: Dict[str, float]
    #: expected crime detections per day at this camera
    daily_rate: float


# A small set of archetypes. Real cities are made of places like these, and
# each one stresses a different part of the severity model.
PROFILES: Dict[str, CameraProfile] = {
    # crime_mix values were rebalanced after removing Vandalism, Burglary,
    # Explosion, Shooting, Assault, and Arson from the taxonomy (rare in the
    # Bengaluru deployment). Each removed class's share was folded into the
    # remaining class in the same profile it most resembles in kind and
    # severity (e.g. Assault's weight moved to Fighting/Robbery/Abuse,
    # Vandalism's to Stealing), so every profile still sums to 1.0.
    "nightlife": CameraProfile(
        label="nightlife junction",
        crime_mix={"Fighting": 0.60, "Robbery": 0.24, "Abuse": 0.16},
        daily_rate=2.4,
    ),
    "retail": CameraProfile(
        label="retail strip",
        crime_mix={"Shoplifting": 0.55, "Stealing": 0.37, "Robbery": 0.08},
        daily_rate=3.1,
    ),
    "transit": CameraProfile(
        label="transit interchange",
        crime_mix={"Stealing": 0.34, "Robbery": 0.38, "Fighting": 0.16,
                   "RoadAccidents": 0.12},
        daily_rate=1.9,
    ),
    "residential": CameraProfile(
        label="residential street",
        crime_mix={"Stealing": 0.64, "Abuse": 0.36},
        daily_rate=0.5,
    ),
    "hotspot": CameraProfile(
        label="high-crime corner",
        crime_mix={"Robbery": 0.60, "Fighting": 0.18, "Abuse": 0.22},
        daily_rate=4.2,
    ),
    "quiet": CameraProfile(
        label="quiet street",
        crime_mix={"Stealing": 0.70, "Abuse": 0.30},
        daily_rate=0.12,
    ),
    "arterial": CameraProfile(
        label="arterial road",
        crime_mix={"RoadAccidents": 0.62, "Stealing": 0.38},
        daily_rate=0.9,
    ),
}

# How profiles are distributed across a city's cameras. Deliberately skewed:
# most places are unremarkable, a few are genuinely bad. Flattening this would
# remove the routing problem entirely.
PROFILE_MIX: List[Tuple[str, float]] = [
    ("quiet", 0.30),
    ("residential", 0.24),
    ("retail", 0.14),
    ("arterial", 0.12),
    ("transit", 0.10),
    ("nightlife", 0.07),
    ("hotspot", 0.03),
]


def assign_profiles(
    network: RoadNetwork, seed: int = 11
) -> Dict[str, CameraProfile]:
    """Give every camera in the network a character."""
    rng = random.Random(seed)
    names = [n for n, _ in PROFILE_MIX]
    weights = [w for _, w in PROFILE_MIX]

    out: Dict[str, CameraProfile] = {}
    cam_ids = sorted(network.cameras)

    # Guarantee at least one genuinely bad corner and one nightlife junction,
    # otherwise a small map can come out uniformly quiet by chance and the
    # demo shows nothing.
    forced = ["hotspot", "nightlife"]
    for i, cam_id in enumerate(cam_ids):
        if i < len(forced) and len(cam_ids) > 4:
            out[cam_id] = PROFILES[forced[i]]
        else:
            out[cam_id] = PROFILES[rng.choices(names, weights=weights, k=1)[0]]
    return out


def simulate_detections(
    network: RoadNetwork,
    days: float = 21.0,
    clips_per_camera_per_day: float = 240.0,
    seed: int = 11,
    now: Optional[float] = None,
    profiles: Optional[Dict[str, CameraProfile]] = None,
) -> List[Detection]:
    """Fabricate a detection stream with the same shape as real inference.

    Parameters
    ----------
    days
        Length of the observation window ending at `now`.
    clips_per_camera_per_day
        How many clips each camera's detector processed per day. This becomes
        the exposure denominator in the risk engine, so it must be present --
        a stream of crime detections with no accompanying Normal clips would
        make every camera look maximally dangerous.

    Returns
    -------
    Detections including Normal rows, unsorted by design (real streams arrive
    out of order, and the engine must not depend on ordering).
    """
    rng = random.Random(seed)
    now = now if now is not None else datetime.now(timezone.utc).timestamp()
    profiles = profiles or assign_profiles(network, seed=seed + 1)

    window_start = now - days * _SECONDS_PER_DAY
    out: List[Detection] = []

    for cam_id in sorted(network.cameras):
        profile = profiles[cam_id]

        # --- crime detections ---------------------------------------------
        expected = profile.daily_rate * days
        n_crimes = _poisson(rng, expected)
        types = list(profile.crime_mix)
        weights = [profile.crime_mix[t] for t in types]

        for k in range(n_crimes):
            ts = rng.uniform(window_start, now)
            crime = rng.choices(types, weights=weights, k=1)[0]
            # Real detectors are not certain. Beta-ish confidence concentrated
            # in the 0.6-0.98 band, which is what a thresholded classifier
            # actually emits.
            conf = min(0.99, max(0.60, rng.betavariate(6.0, 2.2)))
            out.append(
                Detection(
                    camera_id=cam_id, timestamp=ts, crime_type=crime,
                    confidence=conf, clip_id=f"{cam_id}_sim_{k:05d}",
                    video="SIMULATED",
                )
            )

        # --- normal clips (exposure) --------------------------------------
        # One row per camera-day, each standing for a whole day of quiet clips
        # via `count`. Materialising all 240 x 21 x 22 = 110k identical rows
        # would cost memory and buy nothing: the risk engine multiplies by
        # `count` and gets an identical exposure total either way.
        n_days = max(1, int(round(days)))
        per_day = max(1, int(round(clips_per_camera_per_day)))
        for d in range(n_days):
            ts = now - (d + 0.5) * _SECONDS_PER_DAY
            out.append(
                Detection(
                    camera_id=cam_id, timestamp=ts,
                    crime_type=NORMAL_CLASS,
                    confidence=1.0,
                    clip_id=f"{cam_id}_normal_d{d}",
                    video="SIMULATED",
                    count=per_day,
                )
            )

    rng.shuffle(out)  # real streams arrive out of order; the engine must cope
    return out


def _poisson(rng: random.Random, lam: float) -> int:
    """Poisson sample via Knuth's method.

    Poisson is the right distribution for "number of independent events in a
    fixed interval", which is exactly what crime counts over a window are.
    Knuth's method is exact and fine for the small lambdas here; for large
    lambda it would underflow, so we fall back to a normal approximation.
    """
    if lam <= 0:
        return 0
    if lam > 500:
        return max(0, int(rng.gauss(lam, lam**0.5)))
    import math

    limit = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def simulation_summary(
    network: RoadNetwork, profiles: Dict[str, CameraProfile]
) -> str:
    lines = ["Simulated camera profiles (TEST FIXTURE — not real data):"]
    for cam_id in sorted(profiles):
        cam = network.cameras[cam_id]
        p = profiles[cam_id]
        lines.append(
            f"  {cam_id}  {cam.name:<22} {p.label:<22} "
            f"{p.daily_rate:>4.1f} crimes/day"
        )
    return "\n".join(lines)
