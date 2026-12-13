"""
pedsafe — intelligent pedestrian safety routing.

    UCF-Crime -> 3D-CNN -> crime probability -> risk score
              -> virtual road network -> Dijkstra -> explained safer route

The four objectives map onto four subpackages:

    pedsafe.detection  objective 1  video-based crime detection (3D-CNN)
    pedsafe.risk       objective 2  risk scores for pedestrian areas
    pedsafe.routing    objective 3  risk-aware routing algorithm
    pedsafe.routing.explain
                       objective 4  recommend AND explain a safer route

The heavy dependency (PyTorch) is confined to `pedsafe.detection`. Everything
else runs on the standard library, so the risk and routing half of the system
can be developed, tested and demonstrated without a GPU or a dataset.
"""

__version__ = "0.1.0"

from .config import Config, load_config  # noqa: F401
from .taxonomy import (  # noqa: F401
    NUM_CLASSES,
    SEVERITY_WEIGHTS,
    UCF_CRIME_CLASSES,
    severity_of,
)

__all__ = [
    "Config",
    "load_config",
    "UCF_CRIME_CLASSES",
    "NUM_CLASSES",
    "SEVERITY_WEIGHTS",
    "severity_of",
    "__version__",
]
