"""
Where live detections come from.

Two sources behind one interface (`poll(sim_now) -> List[Detection]`):

ReplaySource  -- SIMULATED LIVE. Re-emits detections that the trained model
                 already produced on held-out video, as if they were arriving
                 now. Timestamps are re-based onto a running clock, optionally
                 sped up, and the recording loops. No permissions, no GPU, no
                 camera feeds needed. Every detection it emits is tagged
                 `video="REPLAY:<original path>"` so provenance is never lost.

VideoStreamSource -- the path to REAL live. Reads frames sequentially from an
                 RTSP URL, a webcam index or a video file (no seeking, so it
                 works on streams), builds 16-frame clips and classifies them
                 with any `classify(clip) -> {class: prob}` function. Use
                 `torch_classifier(VideoDetector(...))` for the trained model.

The replay is honest about what it is: the footage is still UCF-Crime clips
assigned to cameras (see geo/cameras.py), and only the ARRIVAL of evidence is
being simulated, not its location.
"""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..risk.scoring import Detection


class Source:
    """Interface. `poll` returns detections whose time is <= sim_now."""

    name = "source"

    def poll(self, sim_now: float) -> List[Detection]:  # pragma: no cover
        raise NotImplementedError

    def status(self) -> dict:
        return {"name": self.name}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Simulated live: replay recorded model detections
# ---------------------------------------------------------------------------


class ReplaySource(Source):
    """Replay a recorded detection stream on a moving clock.

    Parameters
    ----------
    detections
        Recorded model output (e.g. City.detections).
    sim_start
        Simulated time at which the recording's first detection is emitted.
    loop
        Restart at the end. Each loop shifts timestamps by one recording span
        (+ `loop_gap_s`), so time keeps moving forward.
    spread_videos
        If True, each video's clips are re-spaced so different videos start at
        random offsets across the span instead of back-to-back. Makes the demo
        livelier; OFF by default so the replay matches the recording.
    """

    name = "replay"

    def __init__(
        self,
        detections: Sequence[Detection],
        sim_start: float,
        loop: bool = True,
        loop_gap_s: float = 60.0,
        spread_videos: bool = False,
        seed: int = 0,
    ):
        dets = [d for d in detections if not (d.video or "").startswith("HISTORICAL")]
        if not dets:
            raise ValueError("ReplaySource needs at least one model detection")
        t0 = min(d.timestamp for d in dets)
        offsets = [(d.timestamp - t0, d) for d in dets]
        if spread_videos:
            rng = np.random.default_rng(seed)
            span0 = max(o for o, _ in offsets)
            by_video: Dict[str, List[Tuple[float, Detection]]] = {}
            for o, d in offsets:
                by_video.setdefault(d.video or d.camera_id, []).append((o, d))
            offsets = []
            for rows in by_video.values():
                base = min(o for o, _ in rows)
                shift = rng.uniform(0, span0)
                offsets += [((o - base + shift) % max(span0, 1.0), d) for o, d in rows]
        offsets.sort(key=lambda t: t[0])
        self._rows = offsets
        self.span = max(o for o, _ in offsets) + loop_gap_s
        self.sim_start = float(sim_start)
        self.loop = loop
        self._i = 0
        self._loop_n = 0
        self.n_emitted = 0
        self.finished = False

    def poll(self, sim_now: float) -> List[Detection]:
        out: List[Detection] = []
        while not self.finished:
            base = self.sim_start + self._loop_n * self.span
            if self._i >= len(self._rows):
                if not self.loop:
                    self.finished = True
                    break
                self._i = 0
                self._loop_n += 1
                continue
            off, det = self._rows[self._i]
            ts = base + off
            if ts > sim_now:
                break
            out.append(replace(
                det, timestamp=ts,
                video=f"REPLAY:{det.video}" if det.video else "REPLAY",
                clip_id=f"{det.clip_id}#L{self._loop_n}" if det.clip_id else None,
            ))
            self._i += 1
        self.n_emitted += len(out)
        return out

    def status(self) -> dict:
        return {
            "name": self.name, "emitted": self.n_emitted,
            "loop": self._loop_n, "position": self._i, "of": len(self._rows),
            "recording_span_s": round(self.span, 1), "finished": self.finished,
        }


# ---------------------------------------------------------------------------
# Push-based: any producer thread publishes clip results
# ---------------------------------------------------------------------------


class QueueSource(Source):
    """A thread-safe inbox for clip results pushed by another component.

    Use it for producers that are not an HTTP client -- e.g. a consumer
    thread reading an MQTT/Kafka topic where camera boxes publish softmax
    vectors. `publish` never blocks the producer; the engine drains the inbox
    on its next tick (every `tick_s`, 0.5 s by default). For an immediate,
    synchronous update use LiveEngine.ingest (what /api/live/clip does).

    `status()["last_publish_wall"]` lets the engine tell a quiet camera from
    a dead producer (see LiveEngine.field_status).
    """

    name = "queue"

    def __init__(self, name: str = "queue", clock: Callable[[], float] = time.time):
        self.name = name
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: List[Detection] = []
        self.n_published = 0
        self.last_publish_wall: Optional[float] = None

    def publish(self, det: Detection) -> None:
        with self._lock:
            self._pending.append(det)
            self.n_published += 1
            self.last_publish_wall = self._clock()

    def poll(self, sim_now: float) -> List[Detection]:
        with self._lock:
            out, self._pending = self._pending, []
        return out

    def status(self) -> dict:
        return {"name": self.name, "published": self.n_published,
                "last_publish_wall": self.last_publish_wall}


# ---------------------------------------------------------------------------
# Real live: sequential frames from a stream
# ---------------------------------------------------------------------------

Classifier = Callable[[np.ndarray], Dict[str, float]]


class VideoStreamSource(Source):
    """Classify a live stream (RTSP / webcam / file) in a background thread.

    Frames are read strictly in order -- never by seeking -- because a live
    stream cannot seek. Every `clip_len * frame_stride` frames form one
    window; windows overlap by `overlap` like offline inference.

    Timestamps are REAL wall-clock time of the window's middle frame, so a
    ReplaySource and a VideoStreamSource can run side by side only if the
    engine's clock runs at speed 1 (the engine enforces this).
    """

    name = "stream"

    def __init__(
        self,
        url: str,
        camera_id: str,
        classify: Classifier,
        clip_len: int = 16,
        frame_stride: int = 4,
        overlap: float = 0.5,
        detection_threshold: float = 0.5,
        max_fps: Optional[float] = None,
        reconnect_s: float = 5.0,
        clock: Callable[[], float] = time.time,
    ):
        self.url, self.camera_id, self.classify = url, camera_id, classify
        self.clip_len, self.stride = clip_len, frame_stride
        self.span = clip_len * frame_stride
        self.step = max(1, int(self.span * (1.0 - overlap)))
        self.threshold = detection_threshold
        self.max_fps = max_fps
        self.reconnect_s = reconnect_s
        self.clock = clock
        self._pending: List[Detection] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.n_windows = 0
        self.n_frames = 0
        self.last_error: Optional[str] = None
        self.connected = False
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"stream-{camera_id}")

    def start(self) -> "VideoStreamSource":
        self._thread.start()
        return self

    def _open(self):
        import cv2

        src = int(self.url) if str(self.url).isdigit() else self.url
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise IOError(f"cannot open stream {self.url}")
        return cap

    def _run(self) -> None:
        import cv2

        while not self._stop.is_set():
            try:
                cap = self._open()
                self.connected, self.last_error = True, None
                buf: List[Tuple[float, np.ndarray]] = []
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        raise IOError("stream ended or dropped")
                    self.n_frames += 1
                    buf.append((self.clock(), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    if len(buf) >= self.span:
                        self._emit(buf[: self.span])
                        buf = buf[self.step:]
                    if self.max_fps:
                        time.sleep(1.0 / self.max_fps)
                cap.release()
            except Exception as exc:  # noqa: BLE001 -- keep the worker alive
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                if self._stop.wait(self.reconnect_s):
                    break

    def _emit(self, window: List[Tuple[float, np.ndarray]]) -> None:
        from ..detection.infer import detection_from_probs

        frames = np.stack([f for _, f in window[:: self.stride]][: self.clip_len])
        probs = self.classify(frames)
        mid_t = window[len(window) // 2][0]
        det = detection_from_probs(
            self.camera_id, mid_t, probs, self.threshold,
            clip_id=f"{self.camera_id}_{self.n_windows:07d}",
            video=f"STREAM:{self.url}",
        )
        with self._lock:
            self._pending.append(det)
        self.n_windows += 1

    def poll(self, sim_now: float) -> List[Detection]:
        with self._lock:
            out, self._pending = self._pending, []
        return out

    def status(self) -> dict:
        return {"name": self.name, "camera_id": self.camera_id, "url": self.url,
                "connected": self.connected, "frames": self.n_frames,
                "windows": self.n_windows, "last_error": self.last_error}

    def close(self) -> None:
        self._stop.set()


def torch_classifier(detector, temperature: Optional[float] = None) -> Classifier:
    """Wrap a trained detection.infer.VideoDetector as a Classifier.

    Uses the same preprocessing as offline inference (transform_clip,
    train=False) and the detector's calibrated temperature.
    UNTESTED in this environment (no PyTorch / weights here).
    """
    import torch

    from ..detection.dataset import transform_clip

    T = detector.temperature if temperature is None else temperature

    def classify(frames: np.ndarray) -> Dict[str, float]:
        x = transform_clip(frames, detector.cfg.frame_size, train=False)
        t = torch.from_numpy(x[None]).to(detector.device)
        with torch.no_grad():
            p = torch.softmax(detector.model(t) / T, dim=1)[0].cpu().numpy()
        return {n: float(v) for n, v in zip(detector.class_names, p)}

    return classify
