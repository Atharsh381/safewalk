"""Simulated-live and live-stream operation. See engine.py."""

from __future__ import annotations

from typing import Optional

from ..geo.city import City
from .engine import LIVE_BANNER, LiveEngine
from .sources import QueueSource, ReplaySource, Source, VideoStreamSource, torch_classifier


def simulated_live(
    city: City,
    speed: float = 60.0,
    refresh_s: float = 5.0,
    window_hours: float = 6.0,
    half_life_hours: Optional[float] = None,
    loop: bool = True,
    spread_videos: bool = False,
    seed: int = 0,
    engine: Optional[str] = None,
) -> LiveEngine:
    """Turn a loaded City into a simulated-live one.

    The city's recorded detections become the replay; the map starts empty
    and fills in as replayed evidence "arrives".
    """
    recorded = list(city.detections)
    eng = LiveEngine(city, [], speed=speed, refresh_s=refresh_s,
                     window_hours=window_hours, half_life_hours=half_life_hours,
                     engine=engine)
    eng.sources.append(ReplaySource(recorded, sim_start=eng.sim_now(), loop=loop,
                                    spread_videos=spread_videos, seed=seed))
    return eng


__all__ = ["LIVE_BANNER", "LiveEngine", "QueueSource", "ReplaySource", "Source",
           "VideoStreamSource", "simulated_live", "torch_classifier"]
