"""
Inference: surveillance video in, geolocated detections out.

This is the seam between the two halves of the system. Everything upstream is
computer vision; everything downstream is geography and graph search. The
contract between them is deliberately narrow -- a list of
`pedsafe.risk.scoring.Detection` -- which is why the risk and routing code
could be built and tested before the model existed, and why the model can be
swapped without touching anything else.

HOW A LONG VIDEO BECOMES DETECTIONS
-----------------------------------
1. Slide a window of `clip_len * frame_stride` frames along the video, moving
   forward by (1 - overlap) of a window each time.

   The overlap is not decoration. An assault lasting two seconds can straddle
   the boundary between two non-overlapping windows, so each window sees half
   of it and neither sees an assault. A 50% overlap guarantees any event
   shorter than half a window is contained whole in at least one window.

2. Classify each window. The softmax gives a probability per class.

3. Emit a Detection for every window. Windows classified Normal, or below the
   confidence threshold, are emitted as Normal rows -- they carry no danger
   but they prove the camera was watching, which is what the risk engine's
   exposure denominator needs. Dropping them would make a well-monitored
   street with one incident look identical to an unmonitored one.

4. Convert the window's frame position into a wall-clock timestamp using the
   video's start time and frame rate, so the risk engine's time decay has real
   ages to work with.

THE CAMERA REGISTRY
-------------------
A detection is useless to a router until it has a location. The registry maps
camera id -> a node in the road network. It is the only place in the system
where video and geography meet, and it is a plain JSON file precisely so it is
obvious that this mapping is an input to the system, not something the model
infers. UCF-Crime videos have no true coordinates; assigning them is a
modelling assumption and it should be visible in a file you can read.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

from ..config import DetectionConfig
from ..network.graph import Camera, RoadNetwork
from ..risk.scoring import Detection
from ..taxonomy import NORMAL_CLASS
from .dataset import VIDEO_SUFFIXES, VideoRecord, read_clip, transform_clip
from .model import load_checkpoint, resolve_device


# ---------------------------------------------------------------------------
# Camera registry
# ---------------------------------------------------------------------------


@dataclass
class CameraRegistration:
    camera_id: str
    node_id: str
    name: str
    #: Video files or folders whose footage comes from this camera.
    sources: List[str]

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id, "node_id": self.node_id,
            "name": self.name, "sources": self.sources,
        }


class CameraRegistry:
    """camera id <-> network node, plus which footage belongs to which camera."""

    def __init__(self, registrations: Sequence[CameraRegistration]):
        self.registrations = {r.camera_id: r for r in registrations}
        self._by_source: Dict[str, str] = {}
        for r in registrations:
            for s in r.sources:
                self._by_source[str(s)] = r.camera_id

    def camera_for_source(self, source: str) -> Optional[str]:
        s = str(source)
        if s in self._by_source:
            return self._by_source[s]
        # Fall back to matching on the file's parent folder, so you can
        # register a whole directory of footage per camera.
        parent = str(Path(s).parent)
        return self._by_source.get(parent)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps(
                [r.to_dict() for r in self.registrations.values()], indent=2
            )
        )

    @classmethod
    def load(cls, path: str | Path) -> "CameraRegistry":
        data = json.loads(Path(path).read_text())
        return cls([CameraRegistration(**d) for d in data])

    @classmethod
    def from_network(
        cls, network: RoadNetwork, sources_by_camera: Optional[Dict] = None
    ) -> "CameraRegistry":
        """Build a registry skeleton from an existing network.

        Produces one entry per camera with an empty source list, ready for you
        to fill in which footage belongs where. Writing this file by hand is
        the correct workflow -- it is a real-world fact about your deployment,
        not something to generate.
        """
        sources_by_camera = sources_by_camera or {}
        return cls(
            [
                CameraRegistration(
                    camera_id=cam_id,
                    node_id=cam.node_id or network.nearest_node(cam.x, cam.y),
                    name=cam.name,
                    sources=[str(s) for s in sources_by_camera.get(cam_id, [])],
                )
                for cam_id, cam in sorted(network.cameras.items())
            ]
        )


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


def detection_from_probs(
    camera_id: str,
    timestamp: float,
    probs: Dict[str, float],
    threshold: float,
    clip_id: Optional[str] = None,
    video: Optional[str] = None,
    count: int = 1,
    anomaly_score: Optional[float] = None,
    anomaly_threshold: float = 0.5,
) -> Detection:
    """One clip's softmax vector -> a risk-engine Detection.

    Optional anomaly gate (added Oct 2026, see RESEARCH_2026.md). When
    `anomaly_score` is given -- a per-clip score in [0, 1] from a separate
    weakly-supervised video anomaly detector such as DeSC -- it decides
    WHETHER the clip is a crime, and this classifier only decides WHICH:

      * crime iff anomaly_score >= anomaly_threshold;
      * class = argmax over the non-Normal classes;
      * confidence = anomaly_score x P(class | not Normal).

    This is a modelling assumption (anomaly detector and classifier treated
    as answering separate questions), not a result. With `anomaly_score`
    left as None the original rule below applies, byte for byte.

    The single place the "crime vs Normal" rule lives, shared by offline
    inference (detect_video), live streams (live.sources.VideoStreamSource)
    and the HTTP clip hook (api.server /api/live/clip):

      * predicted class = argmax (first one on ties, in the vector's order);
      * it is recorded as a crime only if it is not Normal and its
        probability reaches `threshold`; otherwise the row is Normal with
        confidence 1.0, because it still proves the camera was watching;
      * the FULL vector is kept in `probs` either way (gap N1), so a 0.45
        "Robbery" under the threshold is still weak evidence downstream.

    Needs no PyTorch. Raises ValueError on an empty or negative vector.
    """
    if not probs:
        raise ValueError("probs must contain at least one class")
    clean = {str(k): float(v) for k, v in probs.items()}
    if any(v < 0 or v != v for v in clean.values()):
        raise ValueError("probs must be non-negative numbers")
    if anomaly_score is not None:
        a = min(max(float(anomaly_score), 0.0), 1.0)
        crime_probs = {k: v for k, v in clean.items() if k != NORMAL_CLASS}
        mass = sum(crime_probs.values())
        if crime_probs and mass > 0 and a >= anomaly_threshold:
            cls = max(crime_probs, key=crime_probs.get)
            return Detection(
                camera_id=camera_id, timestamp=float(timestamp),
                crime_type=cls, confidence=a * crime_probs[cls] / mass,
                clip_id=clip_id, video=video, count=max(1, int(count)),
                probs=clean,
            )
        return Detection(
            camera_id=camera_id, timestamp=float(timestamp),
            crime_type=NORMAL_CLASS, confidence=1.0, clip_id=clip_id,
            video=video, count=max(1, int(count)), probs=clean,
        )
    pred = max(clean, key=clean.get)
    conf = clean[pred]
    crime = pred != NORMAL_CLASS and conf >= threshold
    return Detection(
        camera_id=camera_id,
        timestamp=float(timestamp),
        crime_type=pred if crime else NORMAL_CLASS,
        confidence=conf if crime else 1.0,
        clip_id=clip_id,
        video=video,
        count=max(1, int(count)),
        probs=clean,
    )


@dataclass
class ClipPrediction:
    """Raw model output for one window, before it becomes a Detection."""

    start_frame: int
    end_frame: int
    class_name: str
    confidence: float
    probabilities: Dict[str, float]

    @property
    def mid_frame(self) -> float:
        return (self.start_frame + self.end_frame) / 2.0


class VideoDetector:
    """Runs the trained 3D-CNN over videos."""

    def __init__(
        self,
        checkpoint: str | Path,
        cfg: Optional[DetectionConfig] = None,
        device: Optional[str] = None,
        batch_size: int = 8,
        temperature: float = 1.0,
    ):
        if not _TORCH_AVAILABLE:  # pragma: no cover
            raise ImportError("PyTorch is required for inference. See model.py.")
        self.device = resolve_device(device or "auto")
        self.model, self.class_names, saved_cfg = load_checkpoint(
            checkpoint, device=self.device, cfg=cfg
        )
        if cfg is None:
            valid = set(DetectionConfig().__dataclass_fields__)
            cfg = DetectionConfig(
                **{k: v for k, v in saved_cfg.items() if k in valid}
            )
        self.cfg = cfg
        self.batch_size = batch_size
        # Gap N1: temperature fitted on the VALIDATION split by
        # detection.calibration.fit_calibration. 1.0 = uncalibrated.
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = float(temperature)
        self.model.eval()

    # -- core ------------------------------------------------------------

    def predict_video(
        self, path: str | Path, max_windows: Optional[int] = None
    ) -> List[ClipPrediction]:
        """Slide the window across one video and classify every position."""
        path = Path(path)
        record = _make_record(path)
        span = self.cfg.clip_len * self.cfg.frame_stride
        step = max(1, int(span * (1.0 - self.cfg.inference_overlap)))

        starts = list(range(0, max(1, record.n_frames - span + 1), step))
        if not starts:
            starts = [0]
        if max_windows:
            starts = starts[:max_windows]

        preds: List[ClipPrediction] = []
        for i in range(0, len(starts), self.batch_size):
            chunk = starts[i:i + self.batch_size]
            batch = []
            for s in chunk:
                clip = read_clip(
                    record, s, self.cfg.clip_len, self.cfg.frame_stride
                )
                batch.append(
                    transform_clip(clip, self.cfg.frame_size, train=False)
                )
            tensor = torch.from_numpy(np.stack(batch)).to(self.device)

            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(
                    logits / self.temperature, dim=1
                ).cpu().numpy()

            for s, row in zip(chunk, probs):
                idx = int(row.argmax())
                preds.append(
                    ClipPrediction(
                        start_frame=s,
                        end_frame=s + span,
                        class_name=self.class_names[idx],
                        confidence=float(row[idx]),
                        probabilities={
                            n: float(p) for n, p in zip(self.class_names, row)
                        },
                    )
                )
        return preds

    # -- to detections -----------------------------------------------------

    def detect_video(
        self,
        path: str | Path,
        camera_id: str,
        start_time: Optional[float] = None,
        fps: Optional[float] = None,
        max_windows: Optional[int] = None,
    ) -> List[Detection]:
        """Classify a video and emit risk-engine Detections.

        `start_time` is the wall-clock unix time at which the footage begins.
        Defaults to now minus the video's duration, i.e. "this footage just
        finished recording", which is the right assumption for a live feed and
        an explicit one for archives.
        """
        path = Path(path)
        fps = fps or _video_fps(path)
        preds = self.predict_video(path, max_windows=max_windows)
        if not preds:
            return []

        duration = preds[-1].end_frame / max(fps, 1e-6)
        if start_time is None:
            start_time = datetime.now(timezone.utc).timestamp() - duration

        out: List[Detection] = []
        for p in preds:
            ts = start_time + p.mid_frame / max(fps, 1e-6)
            # Below threshold is recorded as Normal, not discarded: it still
            # counts as observation time. The full vector is kept (gap N1).
            # Same rule as live streams and the HTTP hook.
            out.append(detection_from_probs(
                camera_id, ts, p.probabilities, self.cfg.detection_threshold,
                clip_id=f"{path.stem}_{p.start_frame:07d}", video=str(path),
            ))
        return out

    def detect_sources(
        self,
        registry: CameraRegistry,
        root: Optional[str | Path] = None,
        start_time: Optional[float] = None,
        max_windows: Optional[int] = None,
        verbose: bool = True,
    ) -> List[Detection]:
        """Run over every registered source and return one combined stream."""
        out: List[Detection] = []
        for cam_id, reg in sorted(registry.registrations.items()):
            for source in reg.sources:
                p = Path(root) / source if root else Path(source)
                files = _expand_source(p)
                for f in files:
                    if verbose:
                        print(f"  {cam_id}  {f.name}", flush=True)
                    try:
                        out.extend(
                            self.detect_video(
                                f, cam_id, start_time=start_time,
                                max_windows=max_windows,
                            )
                        )
                    except Exception as exc:  # a bad file must not kill a run
                        print(f"    [warn] skipped {f}: {exc}")
        return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(path: Path) -> VideoRecord:
    if path.is_dir():
        n = sum(1 for p in path.iterdir() if p.suffix.lower() in {".jpg", ".png"})
        return VideoRecord(str(path), NORMAL_CLASS, n, is_frame_dir=True)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return VideoRecord(str(path), NORMAL_CLASS, max(n, 1), is_frame_dir=False)


def _video_fps(path: Path, default: float = 30.0) -> float:
    if path.is_dir():
        return default
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return fps if fps and fps > 1.0 else default


def _expand_source(p: Path) -> List[Path]:
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(
            f for f in p.iterdir() if f.suffix.lower() in VIDEO_SUFFIXES
        )
        return files if files else [p]  # a folder of frames is itself one clip source
    return []


def save_detections(path: str | Path, detections: Sequence[Detection]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([d.to_dict() for d in detections], indent=1))
    return p


def load_detections(path: str | Path) -> List[Detection]:
    return [Detection.from_dict(d) for d in json.loads(Path(path).read_text())]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--registry", required=True, help="camera registry JSON")
    ap.add_argument("--root", default=None, help="prefix for relative sources")
    ap.add_argument("--out", default="outputs/detections.json")
    ap.add_argument("--max-windows", type=int, default=None,
                    help="cap windows per video (useful for a quick smoke test)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--calibration", default=None,
                    help="calibration JSON from detection.calibration "
                         "(applies its fitted temperature)")
    args = ap.parse_args()

    temperature = 1.0
    if args.calibration:
        from .calibration import CalibrationArtifact
        temperature = CalibrationArtifact.load(args.calibration).temperature
        print(f"Applying validation-fitted temperature T={temperature:.3f}")

    registry = CameraRegistry.load(args.registry)
    detector = VideoDetector(
        args.checkpoint, batch_size=args.batch_size, temperature=temperature
    )
    print(f"Running {len(registry.registrations)} cameras ...")
    detections = detector.detect_sources(
        registry, root=args.root, max_windows=args.max_windows
    )
    n_crime = sum(1 for d in detections if d.is_crime)
    p = save_detections(args.out, detections)
    print(f"\n{len(detections)} clips, {n_crime} crime detections -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
