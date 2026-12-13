"""Generates notebooks/train_ucf_crime.ipynb. Run this to regenerate it."""

import json
from pathlib import Path

MD = "markdown"
CODE = "code"

cells = [
    (MD, """# Training the pedsafe 3D-CNN on UCF-Crime

Runs on **Google Colab** (free T4) or **Kaggle** (free P100/T4 x2).

Follow the cells in order. Section 3 is a deliberately tiny run that proves the
whole loop works in a few minutes — do not skip it and go straight to the long
training run, because a crash at hour two is expensive and entirely avoidable.

| Section | What it does | Time |
|---|---|---|
| 1 | Check the GPU, install pedsafe | 2 min |
| 2 | Get UCF-Crime, index it | 10–40 min |
| 3 | Smoke test: 2 epochs, 4 classes | 5–15 min |
| 4 | Full training run | 1–6 h |
| 5 | Evaluate on the held-out test split | 10 min |
| 6 | Run the detector, then route on its output | 10 min |
| 7 | Download everything | 1 min |
"""),

    (MD, "## 1. Environment"),
    (CODE, """import subprocess, sys, os
print(sys.version)
try:
    print(subprocess.check_output(["nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader"]).decode().strip())
except Exception:
    print("!! NO GPU DETECTED")
    print("Colab:  Runtime -> Change runtime type -> T4 GPU")
    print("Kaggle: Settings -> Accelerator -> GPU")

IN_COLAB  = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/input")
print("colab:", IN_COLAB, " kaggle:", IN_KAGGLE)"""),

    (MD, """### Install pedsafe

Upload `pedsafe.zip` (Colab: the file browser on the left; Kaggle: add it as a
dataset), then run this cell. PyTorch, OpenCV and NumPy are already installed
on both platforms — do **not** reinstall torch, it wastes minutes and can
break the CUDA build."""),
    (CODE, """import zipfile, glob, os, sys

candidates = glob.glob("/content/pedsafe.zip") + glob.glob("/kaggle/input/**/pedsafe.zip",
                                                           recursive=True) \\
             + glob.glob("pedsafe.zip")
WORK = "/content" if IN_COLAB else ("/kaggle/working" if IN_KAGGLE else ".")

if candidates:
    with zipfile.ZipFile(candidates[0]) as z:
        z.extractall(WORK)
    print("extracted", candidates[0], "->", WORK)
else:
    print("!! pedsafe.zip not found — upload it, then re-run this cell")

ROOT = os.path.join(WORK, "pedsafe")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

!pip install -q PyYAML
import pedsafe
print("pedsafe", pedsafe.__version__, "loaded from", ROOT)"""),

    (MD, """## 2. The dataset

Three ways to get UCF-Crime. Pick one.

**A — Kaggle notebook (easiest).** Add the dataset to your notebook via
*+ Add Input*, then set `DATA_ROOT` to its path under `/kaggle/input/`.

**B — Kaggle API from Colab.** Upload your `kaggle.json` token first.

**C — Google Drive.** If you already downloaded it, mount Drive and point at it.

Whatever you choose, the layout must be `DATA_ROOT/<ClassName>/<video files>`."""),
    (CODE, """# --- A: Kaggle notebook -----------------------------------------------
# DATA_ROOT = "/kaggle/input/ucf-crime-dataset/Train"

# --- B: Kaggle API from Colab -----------------------------------------
# from google.colab import files; files.upload()      # upload kaggle.json
# !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# !pip install -q kaggle
# !kaggle datasets download -d odins0n/ucf-crime-dataset -p /content/data --unzip
# DATA_ROOT = "/content/data/Train"

# --- C: Google Drive ---------------------------------------------------
# from google.colab import drive; drive.mount("/content/drive")
# DATA_ROOT = "/content/drive/MyDrive/UCF_Crime"

DATA_ROOT = "/kaggle/input/ucf-crime-dataset/Train"   # <-- EDIT THIS
import os
print("exists:", os.path.isdir(DATA_ROOT))
if os.path.isdir(DATA_ROOT):
    print(sorted(os.listdir(DATA_ROOT))[:20])"""),

    (MD, """### Index it

Frame counts are read from each video's header and cached, so this is slow the
first time and instant afterwards. Read the class distribution it prints — the
imbalance you see here is the reason `class_balanced_loss` is on by default."""),
    (CODE, """from pedsafe.detection.dataset import scan_dataset, split_by_video, describe_split
from pedsafe.config import Config

cfg = Config.load("configs/default.yaml")

records = scan_dataset(DATA_ROOT, cache_path="outputs/models/dataset_index.json")
print(f"{len(records)} videos indexed\\n")

train_recs, val_recs, test_recs = split_by_video(
    records, cfg.detection.val_fraction, cfg.detection.test_fraction,
    seed=cfg.detection.seed)
for name, recs in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
    print(describe_split(name, recs)); print()"""),

    (MD, """### Size the batch to the GPU

Too large and training dies with an out-of-memory error, often an hour in.
These are conservative starting points for a 16-frame 112x112 clip with mixed
precision; raise them if `nvidia-smi` shows spare memory."""),
    (CODE, """import torch
if torch.cuda.is_available():
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    cfg.detection.batch_size = 4 if gb < 10 else (8 if gb < 17 else 16)
    cfg.detection.num_workers = 2
    print(f"{torch.cuda.get_device_name(0)} ({gb:.0f} GB) -> batch_size "
          f"{cfg.detection.batch_size}")
else:
    cfg.detection.batch_size = 2
    cfg.detection.num_workers = 0
    cfg.detection.mixed_precision = False
    print("CPU only — this will be very slow. Use it for the smoke test only.")"""),

    (MD, """## 3. Smoke test — 2 epochs, 4 classes

The point is not accuracy. The point is to reach the end of an epoch without
crashing, so that the long run in section 4 is a known quantity. If anything is
wrong — a bad path, a batch size that will not fit, a corrupt video — it
surfaces here in minutes instead of hours."""),
    (CODE, """from dataclasses import replace
from pedsafe.detection.train import train

smoke = replace(cfg.detection, epochs=2, freeze_backbone_epochs=1)
_ = train(DATA_ROOT, smoke, out_dir="outputs/models_smoke",
          class_subset=["Assault", "Fighting", "Robbery", "Normal"])"""),

    (MD, """## 4. Full training run

Best checkpoint is selected on **validation macro-F1**, not accuracy —
with this imbalance a model that predicts Normal for everything scores well on
accuracy and detects zero crimes.

Colab disconnects after ~90 minutes idle. Keep the tab visible, and if it does
drop, re-run with `resume="outputs/models/last.pt"`."""),
    (CODE, """history = train(DATA_ROOT, cfg.detection, out_dir="outputs/models",
                center_bias=0.25)   # see README 6.2 on weak labels"""),

    (CODE, """import matplotlib.pyplot as plt

tr = [e["loss"] for e in history["train"]]
va = [e["loss"] for e in history["val"]]
f1 = [e["macro_f1"] for e in history["val"]]
ep = range(1, len(tr) + 1)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot(ep, tr, label="train", color="#3987e5", linewidth=2)
a1.plot(ep, va, label="val", color="#eb6834", linewidth=2)
a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.legend()
a1.set_title("Loss"); a1.grid(alpha=.3)

a2.plot(ep, f1, color="#199e70", linewidth=2)
a2.set_xlabel("epoch"); a2.set_ylabel("macro F1")
a2.set_title("Validation macro-F1 (checkpoint selection metric)"); a2.grid(alpha=.3)
for ax in (a1, a2):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
plt.tight_layout(); plt.savefig("outputs/figures/training_curves.png", dpi=180)
plt.show()

# Rising validation loss while macro-F1 still improves is normal here: the
# loss is class-weighted and the model is trading confidence on Normal for
# recall on rare classes, which is exactly the trade we want."""),

    (MD, """## 5. Evaluate on the held-out test split

The test split has not been touched during training — not for early stopping,
not for checkpoint selection. This is the only time it is read.

Report the **video-level** numbers. Clip-level results are context only: most
clips in an untrimmed anomaly video contain no anomaly, so clip-level accuracy
is measured against labels that are known to be wrong (README §6.2)."""),
    (CODE, """from pedsafe.detection.evaluate import evaluate

results = evaluate("outputs/models/best.pt", test_recs,
                   clips_per_video=5, out_dir="outputs/evaluation")"""),
    (CODE, """from IPython.display import Image, display
display(Image("outputs/evaluation/confusion_matrix.png"))"""),

    (MD, """## 6. Detector → risk map → route

The payoff: run the trained model over footage, then feed the detections
straight into the risk engine and the router.

The camera registry is the one place video meets geography. UCF-Crime clips
have no real coordinates, so assigning them to street corners is a **modelling
assumption** — which is why it lives in a file you write by hand rather than
inside the code."""),
    (CODE, """import json
from pedsafe.network.graph import build_virtual_network
from pedsafe.detection.infer import CameraRegistry, VideoDetector, save_detections

net = build_virtual_network(cfg.network)
net.save("outputs/routes/network.json")

# Assign each camera a slice of the test videos. In a real deployment this
# file describes actual cameras; here it is an explicit, inspectable assumption.
by_cam, cam_ids = {}, sorted(net.cameras)
for i, rec in enumerate(test_recs):
    by_cam.setdefault(cam_ids[i % len(cam_ids)], []).append(rec.path)

registry = CameraRegistry.from_network(net, by_cam)
registry.save("configs/cameras.json")
print(f"{len(cam_ids)} cameras, {len(test_recs)} videos assigned")"""),
    (CODE, """detector = VideoDetector("outputs/models/best.pt", batch_size=8)
detections = detector.detect_sources(registry, max_windows=12)  # cap for speed

n_crime = sum(1 for d in detections if d.is_crime)
print(f"\\n{len(detections)} clips, {n_crime} crime detections")
save_detections("outputs/detections.json", detections)"""),
    (CODE, """from pedsafe.risk.scoring import build_risk_field
from pedsafe.routing.recommender import recommend
from pedsafe.viz.render import save_html

risk = build_risk_field(net, detections, cfg.risk)
print(json.dumps(risk.stats(), indent=2))
print()
for cam_id, cr in risk.hotspots(5):
    print(f"  {cam_id}  {net.cameras[cam_id].name:<22} risk {cr.risk:.3f}  "
          f"({cr.n_detections} detections, mainly {cr.dominant_crime()})")"""),
    (CODE, """nodes = sorted(net.nodes)
rec = recommend(net, risk, nodes[0], nodes[-1], cfg.routing, strategy="knee")
rec.print_report()

save_html("outputs/routes/real_detections.html", net, risk, rec,
          cfg=cfg.viz, simulated=False,
          title="Pedestrian safety routing — real 3D-CNN detections")
print("\\nMap -> outputs/routes/real_detections.html")"""),

    (MD, "## 7. Download everything"),
    (CODE, """import shutil, os
shutil.make_archive("pedsafe_results", "zip", ".", "outputs")
size = os.path.getsize("pedsafe_results.zip") / 1e6
print(f"pedsafe_results.zip  ({size:.1f} MB)")
print("contains: best.pt, splits.json, history.json, detection_results.json,")
print("          confusion_matrix.png, training_curves.png, route HTML + JSON")

if IN_COLAB:
    from google.colab import files
    files.download("pedsafe_results.zip")
else:
    print("\\nKaggle: find it under Output in the right-hand panel.")"""),

    (MD, """---

## What to do next

1. Try `backbone: r2plus1d_18` — factorised (2+1)D convolutions usually beat
   plain 3D at the same cost.
2. Tune `detection_threshold` on the **validation** split, not the test split.
   It sets the false-alarm/miss balance, and false alarms are what erode trust
   in a routing recommendation.
3. Read the confusion matrix rather than the headline number. Shoplifting
   confused with Stealing is mild; **Assault confused with Normal** is the
   failure that routes someone into danger.
4. Run `python experiments/baseline/run_evaluation.py --detections outputs/detections.json`
   for the risk-model and routing evaluations on real detections.
5. If per-class recall is poor, the weak labels are the likely cause, not the
   architecture — see README §6.2 and consider MIL.
"""),
]

nb = {
    "cells": [
        {
            "cell_type": kind,
            "metadata": {},
            "source": src.split("\n"),
            **({"outputs": [], "execution_count": None} if kind == CODE else {}),
        }
        for kind, src in cells
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).parent / "train_ucf_crime.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
