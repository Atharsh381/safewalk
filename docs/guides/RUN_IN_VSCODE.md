# Run PedSafe in VS Code

Tested here on **Python 3.12** (Linux). Not tested on Windows or macOS, and
not tested on Python 3.13/3.14. If `pip install` starts compiling NumPy or
SciPy from source (very slow, or errors about a compiler), use Python 3.12.

## 1. Open the folder

1. Unzip, then in VS Code: **File → Open Folder…** → select the `pedsafe`
   folder (the one containing `README.md`).
2. When asked, install the recommended extension **Python** (it brings the
   Python Debugger with it).

## 2. Create the environment (once)

Open a terminal in VS Code (**Terminal → New Terminal**) and run:

**macOS / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt
```

**Windows (PowerShell)**
```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt
```
If PowerShell refuses to run the activate script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first.

Then **Ctrl+Shift+P** (Cmd+Shift+P on macOS) → **Python: Select
Interpreter** → pick the one in `.venv`.

`requirements-app.txt` is enough to run the app and every test. Install the
full `requirements.txt` only to train or run the video detector (PyTorch,
~2 GB) or to download new road networks (osmnx).

## 3. Run the app

**Run and Debug** panel (Ctrl+Shift+D) → choose one → **F5**:

| Configuration | What you get |
|---|---|
| PedSafe: app, new engine (network) | Uncertainty-aware map: "no data" streets, UNKNOWN stretches, intervals |
| PedSafe: app, LIVE simulated replay (network engine) | Same, with recorded detections replayed live and incremental updates |
| PedSafe: app, legacy baseline engine | The original engine, for comparison |
| PedSafe: run all tests | Full test suite (141 tests) |

Then open **http://127.0.0.1:8000** in a browser. Click **Risk layer** to see
observed streets in colour and unobserved ones as grey dotted "no data"
lines; click **✨ Example** for a route.

The basemap uses OpenStreetMap tiles and needs internet; without it the app
switches to its built-in offline renderer automatically. Routing works either
way.

Same thing from a terminal (with `.venv` active):
```
python app/serve.py --city data/cities/bengaluru.json --engine network
python app/serve.py --city data/cities/bengaluru.json --engine network --live
```

## 4. Push a live clip (live configuration running)

macOS / Linux:
```
curl -X POST http://127.0.0.1:8000/api/live/clip -H "Content-Type: application/json" \
     -d '{"camera_id": "bcam_0008", "probs": {"Robbery": 0.81, "Normal": 0.19}}'
```
Windows PowerShell:
```
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/live/clip `
  -ContentType "application/json" `
  -Body '{"camera_id": "bcam_0008", "probs": {"Robbery": 0.81, "Normal": 0.19}}'
```
The response reports `mode` (`incremental`), `latency_ms` and
`edges_updated`. You can also open http://127.0.0.1:8000/docs for the
interactive API page that FastAPI generates.

## 5. Tests

**Testing** panel (beaker icon) → run all; or in the terminal: `pytest -q`.
`pytest.ini` puts the project root on the import path, so no `PYTHONPATH`
is needed.

## Troubleshooting

- **"Address already in use"**: another server is on port 8000. Stop it, or
  add `"--port", "8001"` to the configuration's `args`.
- **`ModuleNotFoundError: pedsafe`** when running a file directly: run from
  the project root, or use the provided configurations (they set
  `PYTHONPATH`).
- **Torch import errors**: only the detector training/inference scripts need
  PyTorch; the app and tests do not.

## What is in this folder

- `patches/pedsafe_live_updates.diff`: every code, test, config and doc change
  made to your original upload, as one unified diff. The VS Code kit added
  afterwards (`.vscode/`, `pytest.ini`, `requirements-app.txt`, this file,
  `docs/screenshots/`) is not in the diff.
- `docs/screenshots/`: the UI states described in README §7A.
- README **§7A** explains switching between the legacy and new engines, the
  live hook, measured latency and the open `background` setting.
- Not included: the original `.venv` (about 1.3 GB). A virtual environment
  usually breaks when moved to another machine or folder, so step 2 creates a
  fresh one.
