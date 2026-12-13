"""
The City bundle: everything the routing app needs, assembled once.

A "city" is the real street network, the cameras on it, the detections that
have accumulated (from the model, from historical records, or both), and the
risk field computed from them. Building that takes seconds to minutes; a web
request must answer in milliseconds. So it is built once by
`tools/build_city.py`, saved, and loaded by the API server at startup.

Keeping it in one object with one save format also means an experiment is
fully described by a single file. You can hand `city_koramangala.json` to
someone and they can reproduce every route in your report without a network
connection, an API key, or the dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import Config
from ..network.graph import RoadNetwork
from ..risk.scoring import Detection, RiskField, build_field_for_config
from .cameras import CameraDeployment
from .crime_data import is_historical_sensor


@dataclass
class City:
    """A real place, its cameras, its crime evidence, and its risk surface."""

    network: RoadNetwork
    detections: List[Detection]
    config: Config
    label: str = ""
    reference_time: Optional[float] = None
    deployment: Optional[CameraDeployment] = None
    #: Provenance of the detections, so the UI never overstates what it knows.
    has_model_detections: bool = False
    has_historical: bool = False
    simulated: bool = False

    _risk: Optional[RiskField] = field(default=None, repr=False)

    # -- risk --------------------------------------------------------------

    @property
    def risk(self) -> RiskField:
        if self._risk is None:
            # config.uncertainty.engine: "legacy" (default, unchanged) or
            # "network" (Dirichlet posteriors + NetworkRiskField).
            self._risk = build_field_for_config(
                self.network, self.detections, self.config,
                now=self.reference_time,
            )
        return self._risk

    def rebuild_risk(self) -> RiskField:
        self._risk = None
        return self.risk

    # -- provenance --------------------------------------------------------

    def evidence_summary(self) -> Dict[str, object]:
        """What this city actually knows, stated plainly.

        The frontend shows this so a viewer is never left guessing whether a
        risk score came from a trained model, from public records, or from a
        simulator.
        """
        n_hist_cams = sum(1 for c in self.network.cameras if is_historical_sensor(c))
        n_real_cams = len(self.network.cameras) - n_hist_cams
        model_dets = sum(
            1 for d in self.detections
            if d.is_crime and not (d.video or "").startswith("HISTORICAL")
        )
        hist_dets = sum(
            1 for d in self.detections
            if d.is_crime and (d.video or "").startswith("HISTORICAL")
        )
        sources: List[str] = []
        if self.simulated:
            sources.append("SIMULATED detections (not model output)")
        else:
            if self.has_model_detections:
                sources.append("3D-CNN detections on video")
            if self.has_historical:
                sources.append("recorded crime data")
        return {
            "label": self.label,
            "simulated": self.simulated,
            "sources": sources,
            "n_nodes": len(self.network.nodes),
            "n_edges": len(self.network.edges),
            "n_cameras": n_real_cams,
            "n_historical_sensors": n_hist_cams,
            "n_model_detections": model_dets,
            "n_historical_records": hist_dets,
            "street_km": round(self.network.total_length_m() / 1000, 2),
            "is_real_geography": self.network.is_real and not self.network.synthetic_streets,
            "synthetic_streets": self.network.synthetic_streets,
            "reference_time": self.reference_time,
        }

    # -- persistence -------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "label": self.label,
            "reference_time": self.reference_time,
            "simulated": self.simulated,
            "has_model_detections": self.has_model_detections,
            "has_historical": self.has_historical,
            "config": self.config.to_dict(),
            "network": self.network.to_dict(),
            "detections": [d.to_dict() for d in self.detections],
            "deployment": self.deployment.to_dict() if self.deployment else None,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        p.write_text(json.dumps(payload))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "City":
        d = json.loads(Path(path).read_text())
        deployment = None
        if d.get("deployment"):
            dd = d["deployment"]
            deployment = CameraDeployment(
                placement_mode=dd.get("placement_mode", "unknown"),
                assignments=dd.get("assignments", {}),
                area_label=dd.get("area_label", ""),
                note=dd.get("note", ""),
            )
        return cls(
            network=RoadNetwork.from_dict(d["network"]),
            detections=[Detection.from_dict(x) for x in d["detections"]],
            config=Config.from_dict(d.get("config", {})),
            label=d.get("label", ""),
            reference_time=d.get("reference_time"),
            deployment=deployment,
            has_model_detections=d.get("has_model_detections", False),
            has_historical=d.get("has_historical", False),
            simulated=d.get("simulated", False),
        )

    # -- geography helpers used by the API ---------------------------------

    def nearest_node_to_latlng(self, lat: float, lng: float) -> Tuple[str, float]:
        """Snap a real-world coordinate to a graph node.

        Returns (node_id, snap distance in metres). The distance is returned,
        not hidden, because a large snap means the user asked for somewhere
        the network does not cover, and the API must be able to say so rather
        than routing confidently from the wrong street.
        """
        import math

        net = self.network
        m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2 * math.radians(net.origin_lat))
        m_per_deg_lng = 111_412.84 * math.cos(
            math.radians(net.origin_lat)
        ) - 93.5 * math.cos(3 * math.radians(net.origin_lat))
        x = (lng - net.origin_lng) * m_per_deg_lng
        y = (lat - net.origin_lat) * m_per_deg_lat
        nid = net.nearest_node(x, y)
        node = net.nodes[nid]
        return nid, math.hypot(node.x - x, node.y - y)

    def route_polyline(self, node_ids: Sequence[str]) -> List[Dict[str, float]]:
        """Route node ids -> [{lat, lng}, ...] for the map to draw."""
        out = []
        for nid in node_ids:
            lat, lng = self.network.node_latlng(nid)
            out.append({"lat": lat, "lng": lng})
        return out
