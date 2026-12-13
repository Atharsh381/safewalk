"""
SMOKE-MODE FABRICATORS. Numbers produced with these inputs mean NOTHING.

They exist so every experiment in experiments/novelty/run_novelty_experiments.py can be
executed end-to-end without UCF-Crime, a GPU, or downloaded incident data.
They are deliberately built to exercise the failure modes the experiments
are about, so that a broken pipeline shows up as "no effect" rather than
passing silently:

  * the classifier is OVERCONFIDENT (logits scaled by `overconfidence`), so
    temperature scaling has something to fix;
  * it has STRUCTURED confusion: Shoplifting/Stealing often look Normal,
    Fighting and Abuse are confused, Arrest looks like Fighting; so the
    confusion-matrix inversion has something to fix;
  * incidents are concentrated in hotspots with an evening peak, so spatial
    and time-of-day structure exist to be learned.

Never put a smoke number in a paper, slide or abstract.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..detection.calibration import CalibrationArtifact, fit_calibration, softmax
from ..geo.benchmark import ClipBank, unproject_xy
from ..geo.crime_data import CrimeIncident
from ..network.graph import RoadNetwork
from ..taxonomy import NORMAL_CLASS, UCF_CRIME_CLASSES

SMOKE_BANNER = ("!! SMOKE MODE: fabricated classifier, clip bank and incidents. "
                "Numbers are MEANINGLESS and must never be reported. !!")


@dataclass
class SmokeClassifier:
    val_logits: np.ndarray
    val_labels: np.ndarray
    test_logits: np.ndarray
    test_labels: np.ndarray
    class_names: List[str]
    overconfidence: float

    def calibration(self) -> CalibrationArtifact:
        return fit_calibration(self.val_logits, self.val_labels, self.class_names,
                               split_name="validation(SMOKE)")

    def clip_bank_raw(self) -> ClipBank:
        """TEST clips at temperature 1 (uncalibrated softmax)."""
        return ClipBank.from_arrays(softmax(self.test_logits), self.test_labels,
                                    self.class_names, source_split="test(SMOKE)")

    def val_probs(self, temperature: float = 1.0) -> np.ndarray:
        return softmax(self.val_logits, temperature)


def smoke_classifier(seed: int = 7, n_val_per_class: int = 80,
                     n_test_per_class: int = 120, n_val_normal: int = 600,
                     n_test_normal: int = 900,
                     overconfidence: float = 2.5) -> SmokeClassifier:
    names = list(UCF_CRIME_CLASSES)
    idx = {c: i for i, c in enumerate(names)}
    n = len(names)
    signal = np.full(n, 1.6)
    signal[idx[NORMAL_CLASS]] = 2.2
    confusers = [  # (true, confused-with, strength)
        ("Shoplifting", NORMAL_CLASS, 1.3), ("Stealing", NORMAL_CLASS, 1.1),
        ("Fighting", "Abuse", 0.9), ("Abuse", "Fighting", 0.9),
        ("Arrest", "Fighting", 0.8), ("Robbery", "Stealing", 0.6),
        (NORMAL_CLASS, "Stealing", 0.35), (NORMAL_CLASS, "Shoplifting", 0.35),
    ]
    rng = np.random.default_rng(seed)

    def draw(n_per: int, n_norm: int) -> Tuple[np.ndarray, np.ndarray]:
        labels = np.concatenate([np.full(n_norm if c == NORMAL_CLASS else n_per, i)
                                 for i, c in enumerate(names)])
        z = rng.normal(0.0, 1.0, size=(len(labels), n))
        z[np.arange(len(labels)), labels] += signal[labels]
        for a, b, s in confusers:
            m = labels == idx[a]
            z[m, idx[b]] += s * rng.uniform(0.3, 1.7, size=m.sum())
        return z * overconfidence, labels

    vl, vy = draw(n_val_per_class, n_val_normal)
    tl, ty = draw(n_test_per_class, n_test_normal)
    return SmokeClassifier(vl, vy, tl, ty, names, overconfidence)


def smoke_incidents(network: RoadNetwork, t0: float, t1: float, seed: int = 7,
                    n: int = 1500, n_hotspots: int = 6,
                    hotspot_share: float = 0.7) -> List[CrimeIncident]:
    rng = random.Random(seed)
    xs = [nd.x for nd in network.nodes.values()]
    ys = [nd.y for nd in network.nodes.values()]
    hot = [(rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
           for _ in range(n_hotspots)]
    classes = [c for c in UCF_CRIME_CLASSES if c != NORMAL_CLASS]
    hour_w = [1.0 + 0.8 * np.cos(2 * np.pi * (h - 21) / 24.0) for h in range(24)]
    out: List[CrimeIncident] = []
    for i in range(n):
        if rng.random() < hotspot_share:
            hx, hy = rng.choice(hot)
            x, y = hx + rng.gauss(0, 80), hy + rng.gauss(0, 80)
        else:
            x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        lat, lng = unproject_xy(network, x, y)
        day = rng.uniform(t0, t1)
        day0 = day - (day % 86400.0)
        h = rng.choices(range(24), weights=hour_w)[0]
        ts = min(t1 - 1.0, max(t0, day0 + h * 3600.0 + rng.uniform(0, 3600.0)))
        c = rng.choice(classes)
        out.append(CrimeIncident(lat=lat, lng=lng, timestamp=ts, category=c,
                                 mapped_class=c, source="SMOKE",
                                 incident_id=f"smoke{i}"))
    return out
