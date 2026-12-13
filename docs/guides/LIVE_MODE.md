# PedSafe — live mode

Two ways to run PedSafe "live". The server, router, explanations and web app
are the same in both; only the source of detections changes.

| Mode | Command flag | What arrives | Needs |
|---|---|---|---|
| **Simulated live** | `--live` | The model's recorded detections, replayed as if happening now | Nothing extra |
| **Real streams** | `--stream CAM=URL` | New detections from a live camera, webcam or file | Trained checkpoint, PyTorch, a feed you are allowed to use |

## 1. Simulated live (start here)

```
python app/serve.py --city data/cities/bengaluru.json --live
# open http://127.0.0.1:8000
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--speed` | 60 | Simulated seconds per real second. 60 = the 1.5-hour recording replays in ~90 s |
| `--refresh` | 5 | Seconds between risk-map rebuilds (~1.8 s per rebuild on Bengaluru) |
| `--window-hours` | 6 | Only the last N simulated hours of evidence are kept |
| `--half-life-hours` | config (7 days) | **Demo setting** to make decay visible, e.g. `1`. Not a calibrated value |
| `--spread` | off | Start each replayed video at a random offset instead of back-to-back |

In the web app, the "LIVE · SIMULATED" panel shows the simulated clock,
evidence in the window, map version and replay progress. Pause/Resume and a
speed selector control the replay. Alerts appear when a camera newly enters
the high or severe band; click one to zoom to it. Hotspots and the risk layer
refresh by themselves; routes always use the latest map.

**What is and is not live.** Only the *arrival time* of evidence is
simulated. The footage is still held-out UCF-Crime video assigned to camera
positions (see `geo/cameras.py`), so the hotspots are still a demonstration,
not real Bengaluru crime. The panel shows this banner at all times.

**Known replay artefact.** The recording spans ~1.5 hours. With the default
6-hour window and looping on, the window can hold the same clips from several
loops. The risk score is a rate (evidence / clips observed), so repeated
loops do not inflate it, but the "evidence in window" count does grow. Set
`--window-hours 1.5` to keep one loop's worth.

## 2. Real streams (when you have a trained model and a feed)

```
python app/serve.py --city data/cities/bengaluru.json \
    --stream bcam_0001=rtsp://user:pass@192.168.1.20:554/stream1 \
    --stream bcam_0002=0 \
    --checkpoint outputs/models/run_8class/best.pt \
    --calibration outputs/evaluation/calibration.json
```

`0` is the first webcam; a video file path also works. Each stream runs in
its own thread, reads frames in order (streams cannot seek), classifies every
16-frame window with the trained model at its calibrated temperature, and
reconnects if the feed drops. Speed is forced to 1 because timestamps are real.

**Not yet tested here:** this environment has no PyTorch, no weights and no
camera. The stream reader, windowing and threading are tested with a
synthetic video and a dummy classifier (`tests/test_live.py`); the
`torch_classifier` wrapper and RTSP connectivity are not. OpenCV normally
opens RTSP URLs through its FFmpeg backend, but check with your cameras.

Before pointing it at people: get consent/permission, and check the
applicable privacy law with your institution (in India, likely the Digital
Personal Data Protection Act, 2023).

## 3. How it works

```
sources ──poll every 0.5 s──▶ rolling window ──every --refresh s──▶ rebuild risk field
                                                                       │ (built + warmed off the request path)
                                              swap into City, version+1 ▼
                              /api/city, /api/hotspots, /api/risk-overlay, /api/route
                                              web app polls /api/live/status every 2 s
```

Files: `pedsafe/live/sources.py` (ReplaySource, VideoStreamSource,
torch_classifier), `pedsafe/live/engine.py` (clock, window, rebuild, alerts),
new endpoints in `pedsafe/api/server.py` (`/api/live/status`,
`/api/live/events`, `/api/live/control`), live panel in `app/webapp/index.html`,
flags in `app/serve.py`, tests in `tests/test_live.py`.

By default the live engine rebuilds the **legacy** risk field every
`--refresh` seconds. With `--engine network` it instead updates
incrementally: each clip updates one camera's Dirichlet posterior and only
the streets inside that camera's 500 m footprint (about 6 ms per camera on
Bengaluru in this sandbox), and full revaluations run only when count
discounting has drifted by more than 5 %. Cameras can also push results with
`POST /api/live/clip`. A failed update keeps the previous map and marks it
STALE in route reports. Details, measured latency and the open
`uniform` / `coverage_weighted` decision: README §7A.

```
python app/serve.py --city data/cities/bengaluru.json --live --engine network
```

The live panel then shows the engine, the last update's cost (ms, streets
touched) and "Map as of …", which turns amber with "STALE" when updates fail
or a stream is down.

**Pre-existing, not changed:** the panel banner always reads "SIMULATED
LIVE … replayed", also when `--stream` sources deliver real footage.
