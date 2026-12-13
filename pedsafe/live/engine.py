"""
The live engine: keeps the city's risk map up to date while the server runs.

    sources ──poll──▶ rolling window ──every refresh_s──▶ rebuild risk field
                                                          │
                                   swap into City (atomic) ▼
                                   server + web app see the new map

DESIGN
------
* A simulated clock. `sim_now = sim_start + (wall - wall_start) * speed`.
  speed 60 means one real second = one simulated minute, so a 1.5-hour
  recording replays in 90 s. Stream sources need real time, so the engine
  refuses speed != 1 when any VideoStreamSource is attached.
* A rolling window. Only detections from the last `window_hours` are kept.
  Old evidence therefore leaves the map, instead of piling up forever.
* Rebuild off the request path. The new RiskField is built and fully warmed
  in the engine thread, then swapped into the City in one assignment, so a
  route request never sees a half-built map.
* Alerts. After each rebuild, cameras that newly entered the high or severe
  band are logged as events the web app can show.

DEMO SETTING TO STATE OPENLY: with a 1.5-hour recording, the default 7-day
half-life never decays anything. `half_life_hours` lets the demo show decay
at a visible speed; it is a presentation setting, not a calibrated value.

TWO ENGINES (`engine=`, default `city.config.uncertainty.engine`)
---------------------------------------------------------------
"legacy"  : unchanged. Every `refresh_s` the whole legacy RiskField is
            rebuilt from the window.
"network" : incremental. Each tick (and each /api/live/clip call) runs

              clip -> soft true-class evidence -> that camera's Dirichlet
              posterior (IncrementalPosteriors.add / expire)
                   -> resample that camera's scenarios
                   -> recompute ONLY the edges in its 500 m kernel footprint
                   -> swap the new field snapshot into the City

            A full revaluation (all cameras re-discounted at the current
            time, kappa re-resolved) runs only when the count discount
            accumulated since the last one exceeds `revalue_drift_tol`.
            When a camera's last clip leaves the window its posterior is
            exactly alpha0 again and its edges fall back to the unobserved
            background.

FALLBACK
--------
Updates are copy-on-write: a failed update leaves the previous field in the
City, untouched. The engine then schedules a full resync from the posterior
store on the next tick. `field_status()` reports the time the served field
was last confirmed current and, if updates are failing or a stream is down,
`stale=True` with the reasons; the route report repeats it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable, Deque, Dict, List, Optional, Sequence

from ..geo.city import City
from ..risk.scoring import Detection, build_risk_field
from ..routing.explain import risk_band
from .sources import Source, VideoStreamSource

_SECONDS_PER_DAY = 86_400.0

LIVE_BANNER = (
    "SIMULATED LIVE: recorded model detections on held-out UCF-Crime video "
    "are replayed as if arriving now. The footage-to-camera assignment is "
    "still assumed; only the arrival of evidence is live."
)

_ALERT_BANDS = ("high", "severe")


class LiveEngine:
    def __init__(
        self,
        city: City,
        sources: Sequence[Source],
        speed: float = 60.0,
        refresh_s: float = 5.0,
        window_hours: float = 6.0,
        half_life_hours: Optional[float] = None,
        tick_s: float = 0.5,
        wall_clock: Callable[[], float] = time.time,
        sim_start: Optional[float] = None,
        engine: Optional[str] = None,
        sensor=None,
    ):
        if speed <= 0:
            raise ValueError("speed must be positive")
        if any(isinstance(s, VideoStreamSource) for s in sources) and speed != 1.0:
            raise ValueError("real streams need speed=1 (they use wall-clock time)")
        self.city = city
        self.sources = list(sources)
        self.speed = float(speed)
        self.refresh_s = float(refresh_s)
        self.window_s = float(window_hours) * 3600.0
        self.tick_s = tick_s
        self._wall = wall_clock
        self._wall_start = wall_clock()
        self.sim_start = self._wall_start if sim_start is None else float(sim_start)
        self._paused_at: Optional[float] = None
        self._paused_total = 0.0

        rcfg = city.config.risk
        rcfg = replace(rcfg, max_age_days=max(rcfg.max_age_days, window_hours / 24.0))
        if half_life_hours is not None:
            rcfg = replace(rcfg, half_life_days=half_life_hours / 24.0)
        self.rcfg = rcfg
        self.half_life_hours = half_life_hours

        self._window: Deque[Detection] = deque()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.version = 0
        self.last_rebuild_s: Optional[float] = None
        self.last_rebuild_sim: Optional[float] = None
        self.n_received = 0
        self.events: Deque[dict] = deque(maxlen=200)
        self._event_id = 0
        self._prev_band: Dict[str, str] = {}

        # -- engine selection (see module docstring) ----------------------
        ucfg = city.config.uncertainty
        self.mode = engine or ucfg.engine
        if self.mode not in ("legacy", "network"):
            raise ValueError("engine must be 'legacy' or 'network'")
        if half_life_hours is not None:
            # The demo half-life drives count discounting in the network
            # engine, as it drives evidence decay in the legacy one.
            ucfg = replace(ucfg, count_half_life_days=half_life_hours / 24.0)
        self.ucfg = ucfg
        # Writers (ticks, API ingest, revaluations) are serialised here;
        # route requests never take it -- they read city._risk, which is
        # only ever replaced by a complete snapshot.
        self._update_lock = threading.RLock()
        self._store = None
        self._kernels = None
        if self.mode == "network":
            from ..risk.network_field import KernelCache
            from ..risk.posterior import IncrementalPosteriors, sensor_from_config

            self.sensor = sensor or sensor_from_config(ucfg)
            self._store = IncrementalPosteriors(
                self.sensor, ucfg, self.rcfg, window_s=self.window_s,
                known_cameras=city.network.cameras, valuation_time=self.sim_now())
            self._kernels = KernelCache(city.network, self.rcfg, ucfg.distance)
        self.last_update_ms: Optional[float] = None
        self.last_update_edges: Optional[int] = None
        self.last_update_kind: Optional[str] = None
        self.n_incremental = 0
        self.n_revaluations = 0
        self.last_error: Optional[str] = None
        self.last_error_wall: Optional[float] = None
        self.last_ok_wall: Optional[float] = None
        self.checked_sim: Optional[float] = None  # field confirmed current at
        self._needs_full = False

        # Start from an empty map: nothing has "arrived" yet.
        self._rebuild()

    # -- clock ---------------------------------------------------------------

    def sim_now(self) -> float:
        wall = self._paused_at if self._paused_at is not None else self._wall()
        return self.sim_start + (wall - self._wall_start - self._paused_total) * self.speed

    def pause(self) -> None:
        with self._lock:
            if self._paused_at is None:
                self._paused_at = self._wall()

    def resume(self) -> None:
        with self._lock:
            if self._paused_at is not None:
                self._paused_total += self._wall() - self._paused_at
                self._paused_at = None

    def set_speed(self, speed: float) -> None:
        """Change speed without making the simulated clock jump."""
        if speed <= 0:
            raise ValueError("speed must be positive")
        if any(isinstance(s, VideoStreamSource) for s in self.sources) and speed != 1.0:
            raise ValueError("real streams need speed=1")
        with self._lock:
            now_sim = self.sim_now()
            self._wall_start = self._paused_at if self._paused_at is not None else self._wall()
            self._paused_total = 0.0
            self.sim_start = now_sim
            self.speed = float(speed)

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    # -- work ----------------------------------------------------------------

    def step(self) -> int:
        """Pull from every source once. Returns how many detections arrived."""
        if self.paused:
            return 0
        now = self.sim_now()
        new: List[Detection] = []
        for s in self.sources:
            new.extend(s.poll(now))
        self._window_add(new, now)
        if self.mode == "network":
            self._apply(new, now)
        return len(new)

    def _window_add(self, new: Sequence[Detection], now: float) -> None:
        with self._lock:
            for d in sorted(new, key=lambda d: d.timestamp):
                if not self._window or d.timestamp >= self._window[-1].timestamp:
                    self._window.append(d)
                else:  # late arrival (e.g. pushed over HTTP): keep it sorted
                    i = len(self._window) - 1
                    while i >= 0 and self._window[i].timestamp > d.timestamp:
                        i -= 1
                    self._window.insert(i + 1, d)
            cutoff = now - self.window_s
            while self._window and self._window[0].timestamp < cutoff:
                self._window.popleft()
            self.n_received += len(new)

    # -- network engine: incremental updates ---------------------------------

    def ingest(self, dets: Sequence[Detection]) -> dict:
        """Apply clip results now (what /api/live/clip calls).

        Network engine: synchronous incremental update; returns timings.
        Legacy engine: the clips join the window and appear at the next
        scheduled rebuild (every refresh_s).
        """
        now = self.sim_now()
        self._window_add(dets, now)
        if self.mode != "network":
            return {"mode": "queued_for_rebuild", "version": self.version,
                    "next_rebuild_within_s": self.refresh_s}
        return self._apply(dets, now)

    def _apply(self, dets: Sequence[Detection], now: float) -> dict:
        from ..risk.network_field import NetworkRiskField

        with self._update_lock:
            t0 = time.perf_counter()
            try:
                store = self._store
                dirty = set()
                rejected = 0
                for d in dets:
                    cid = store.add(d, now)
                    if cid is None:
                        rejected += 1
                    else:
                        dirty.add(cid)
                dirty |= store.expire(now)
                field = self.city._risk  # noqa: SLF001
                if (self._needs_full or not isinstance(field, NetworkRiskField)
                        or store.drift(now) > self.ucfg.revalue_drift_tol):
                    self._revalue_locked(now)
                    out = {"mode": "revaluation"}
                elif dirty:
                    posts = {cid: store.posterior(cid) for cid in dirty}
                    new, st = field.with_camera_updates(posts, valuation_time=store.t_v)
                    self._swap(new, now, kind="incremental",
                               edges=int(st["edges_updated"]))
                    self.n_incremental += 1
                    out = {"mode": "incremental", "cameras": sorted(dirty)}
                else:
                    out = {"mode": "noop"}
                    self._mark_ok(now)
            except Exception as exc:  # serve the last consistent field
                self._needs_full = True
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.last_error_wall = self._wall()
                raise
            ms = (time.perf_counter() - t0) * 1000.0
            if out["mode"] != "noop":
                self.last_update_ms = ms
            out.update({"latency_ms": round(ms, 2), "version": self.version,
                        "rejected": rejected,
                        "edges_updated": (self.last_update_edges
                                          if out["mode"] != "noop" else 0)})
            return out

    def _revalue_locked(self, now: float) -> None:
        """Full revaluation: every camera re-discounted at `now`, kappa
        re-resolved, every edge recomputed (kernels come from the cache)."""
        from ..risk.network_field import field_from_posteriors

        self._store.expire(now)
        self._store.revalue(now)
        field = field_from_posteriors(
            self.city.network, self._store.snapshot(), self.rcfg, self.ucfg,
            kernel_cache=self._kernels, valuation_time=now)
        self._swap(field, now, kind="revaluation", edges=len(self.city.network.edges))
        self.n_revaluations += 1
        self._needs_full = False

    def _swap(self, field, now: float, kind: str, edges: int) -> None:
        with self._lock:
            dets = list(self._window)
            # Swap: each is one reference assignment, read by request handlers.
            self.city.detections = dets
            self.city.reference_time = now
            self.city.has_model_detections = bool(dets)
            self.city._risk = field  # noqa: SLF001 -- City owns no public setter
            self.version += 1
            self.last_rebuild_sim = now
            self.last_update_kind = kind
            self.last_update_edges = edges
            self._mark_ok(now)
            self._log_alerts(field, now)

    def _mark_ok(self, now: float) -> None:
        self.last_ok_wall = self._wall()
        self.checked_sim = now
        self.last_error = None

    def _rebuild(self) -> None:
        if self.mode == "network":
            t0 = time.time()
            now = self.sim_now()
            with self._update_lock:
                try:
                    self._revalue_locked(now)
                except Exception as exc:
                    self._needs_full = True
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    self.last_error_wall = self._wall()
                    raise
            self.last_rebuild_s = time.time() - t0
            return
        t0 = time.time()
        now = self.sim_now()
        with self._lock:
            dets = list(self._window)
        field = build_risk_field(self.city.network, dets, self.rcfg, now=now)
        field.all_edge_risks()  # warm fully before anyone can see it
        with self._lock:
            # Swap: each is one reference assignment, read by request handlers.
            self.city.detections = dets
            self.city.reference_time = now
            self.city.has_model_detections = bool(dets)
            self.city._risk = field  # noqa: SLF001 -- City owns no public setter
            self.version += 1
            self.last_rebuild_s = time.time() - t0
            self.last_rebuild_sim = now
            self._mark_ok(now)
            self._log_alerts(field, now)

    def _log_alerts(self, field, now: float) -> None:
        bands = {cid: risk_band(cr.risk) for cid, cr in field.camera_risks.items()}
        for cid, band in bands.items():
            before = self._prev_band.get(cid, "low")
            if band in _ALERT_BANDS and before not in _ALERT_BANDS:
                cr = field.camera_risks[cid]
                cam = self.city.network.cameras.get(cid)
                lat, lng = (self.city.network.camera_latlng(cid) if cam else (None, None))
                self._event_id += 1
                self.events.append({
                    "id": self._event_id, "sim_time": now,
                    "camera_id": cid, "camera_name": cam.name if cam else cid,
                    "lat": lat, "lng": lng, "band": band,
                    "risk": round(cr.risk, 3), "dominant_crime": cr.dominant_crime(),
                })
        self._prev_band = bands

    def run_forever(self) -> None:
        next_rebuild = time.time() + self.refresh_s
        while not self._stop.is_set():
            try:
                self.step()
                if (self.mode == "legacy" and time.time() >= next_rebuild
                        and not self.paused):
                    self._rebuild()
                    next_rebuild = time.time() + self.refresh_s
            except Exception as exc:  # noqa: BLE001 -- never kill the live loop
                if self.mode == "legacy":
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    self.last_error_wall = self._wall()
                self._event_id += 1
                self.events.append({"id": self._event_id, "error": repr(exc),
                                    "sim_time": self.sim_now()})
            self._stop.wait(self.tick_s)

    def start(self) -> "LiveEngine":
        for s in self.sources:
            if isinstance(s, VideoStreamSource) and not s._thread.is_alive():  # noqa: SLF001
                s.start()
        self._thread = threading.Thread(target=self.run_forever, daemon=True,
                                        name="pedsafe-live")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        for s in self.sources:
            s.close()

    # -- reporting -----------------------------------------------------------

    def status(self) -> dict:
        now = self.sim_now()
        with self._lock:
            n_window = len(self._window)
            n_crime = sum(1 for d in self._window if d.is_crime)
        return {
            "live": True,
            "banner": LIVE_BANNER,
            "running": bool(self._thread and self._thread.is_alive()),
            "paused": self.paused,
            "speed": self.speed,
            "sim_time": now,
            "sim_time_iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "version": self.version,
            "last_rebuild_s": round(self.last_rebuild_s or 0.0, 3),
            "refresh_s": self.refresh_s,
            "window_hours": self.window_s / 3600.0,
            "half_life_hours": (self.half_life_hours if self.half_life_hours
                                is not None else self.rcfg.half_life_days * 24.0),
            "detections_in_window": n_window,
            "crime_detections_in_window": n_crime,
            "received_total": self.n_received,
            "sources": [s.status() for s in self.sources],
            "last_event_id": self._event_id,
            "engine": self.mode,
            "field": self.field_status(),
        }

    def field_status(self) -> dict:
        """Is the risk map being served current? Repeated in route reports.

        `as_of` is the (engine-clock) time the served map was last UPDATED,
        i.e. when the field now in the City was produced; it is the staleness
        timestamp. `checked_at` is the last tick on which the engine ran
        successfully (it advances on no-op ticks too). When updates fail or a
        stream is down, `stale` is True and `reasons` says why.
        """
        now_sim = self.sim_now()
        wall = self._wall()
        reasons: List[str] = []
        if self.last_error is not None:
            reasons.append(f"the last live update failed ({self.last_error}); "
                           "serving the previous consistent map")
        for src in self.sources:
            st = src.status()
            if st.get("connected") is False and (
                    isinstance(src, VideoStreamSource) or "connected" in st):
                cam = st.get("camera_id") or st.get("name")
                err = st.get("last_error")
                reasons.append(f"stream {cam} is disconnected"
                               + (f" ({err})" if err else ""))
        started = self._thread is not None
        if started and not self._thread.is_alive() and not self._stop.is_set():
            reasons.append("the live engine thread has stopped")
        if (started and not self.paused and self.last_ok_wall is not None
                and wall - self.last_ok_wall > self.ucfg.stale_after_s):
            reasons.append(f"no successful update for {wall - self.last_ok_wall:.0f} s")
        as_of = self.last_rebuild_sim
        field = self.city._risk  # noqa: SLF001
        return {
            "live": True,
            "engine": self.mode,
            "version": self.version,
            "as_of": as_of,
            "as_of_iso": (datetime.fromtimestamp(as_of, tz=timezone.utc).isoformat()
                          if as_of is not None else None),
            "age_s": (round(max(0.0, now_sim - as_of), 1) if as_of is not None else None),
            "checked_at": self.checked_sim,
            "wall_age_s": (round(max(0.0, wall - self.last_ok_wall), 1)
                           if self.last_ok_wall is not None else None),
            "stale": bool(reasons),
            "reasons": reasons,
            "valuation_time": getattr(field, "valuation_time", None),
            "last_update_kind": self.last_update_kind,
            "last_update_ms": (round(self.last_update_ms, 2)
                               if self.last_update_ms is not None else None),
            "last_update_edges": self.last_update_edges,
            "n_incremental": self.n_incremental,
            "n_revaluations": self.n_revaluations,
        }

    def events_since(self, since: int = 0) -> List[dict]:
        with self._lock:
            return [e for e in self.events if e["id"] > since]
