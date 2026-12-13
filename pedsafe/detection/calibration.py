"""
Classifier calibration and the confusion matrix used as a sensor model.

Research gap 1 (gap-analysis item N1): the rest of PedSafe used to treat the
softmax confidence as if it were a trustworthy probability. It is not, until
it has been calibrated, and even a calibrated classifier confuses classes in
systematic ways (e.g. Fighting predicted as Abuse). This module produces the
two artefacts the confusion-aware posterior (risk/posterior.py) needs:

  1. a temperature T fitted on the VALIDATION split (Guo et al.-style
     temperature scaling: softmax(logits / T), one scalar, minimises NLL);
  2. a Dirichlet-smoothed confusion matrix C[y, k] = P(pred = k | true = y),
     also measured on the validation split.

RULE: never fit either on the test split. `fit_calibration` refuses a split
named "test" so the mistake fails loudly instead of leaking into results.

Everything here is NumPy/SciPy only, so it runs without PyTorch: export
validation logits once (see `collect_logits` in evaluate.py), then calibrate
on a CPU.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Basic probability utilities
# ---------------------------------------------------------------------------


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood of the true labels."""
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score (mean squared error to the one-hot label)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    """Top-label ECE with equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def binary_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE for a binary probability (used for camera-level H1 tests)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p >= lo) & ((p < hi) if i < n_bins - 1 else (p <= hi))
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray,
    bounds: tuple = (0.05, 20.0),
) -> float:
    """Scalar temperature minimising validation NLL (bounded 1-D search)."""
    from scipy.optimize import minimize_scalar

    labels = np.asarray(labels, dtype=np.int64)
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    res = minimize_scalar(
        lambda logT: nll(softmax(logits, np.exp(logT)), labels),
        bounds=(lo, hi), method="bounded",
    )
    return float(np.exp(res.x))


def confusion_counts(
    labels: np.ndarray, preds: np.ndarray, n_classes: int
) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.float64)
    np.add.at(cm, (np.asarray(labels, int), np.asarray(preds, int)), 1.0)
    return cm


def smoothed_confusion(counts: np.ndarray, smoothing: float = 1.0) -> np.ndarray:
    """Row-normalised C[y, k] = P(pred = k | true = y), Dirichlet-smoothed.

    Smoothing is the posterior mean under a symmetric Dirichlet(smoothing)
    prior on each row, so a (true, pred) pair never seen on validation gets a
    small non-zero probability instead of an impossible zero.
    """
    c = np.asarray(counts, dtype=np.float64) + float(smoothing)
    return c / c.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Artefact
# ---------------------------------------------------------------------------


@dataclass
class CalibrationArtifact:
    """Everything the risk engine needs from the validation split."""

    class_names: List[str]
    temperature: float
    confusion_counts: List[List[float]]
    smoothing: float = 1.0
    split: str = "validation"
    n_samples: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
    #: Optional deployment class prior pi(y). None -> use validation label
    #: frequencies. Declare it explicitly in the paper: UCF-Crime's class
    #: balance is NOT a street's class balance (see stress test "prior shift").
    class_prior: Optional[List[float]] = None

    @property
    def C(self) -> np.ndarray:
        return smoothed_confusion(np.array(self.confusion_counts), self.smoothing)

    def prior(self) -> np.ndarray:
        if self.class_prior is not None:
            p = np.asarray(self.class_prior, dtype=np.float64)
        else:
            p = np.asarray(self.confusion_counts, dtype=np.float64).sum(axis=1) + 1.0
        return p / p.sum()

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationArtifact":
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def identity(cls, class_names: Sequence[str]) -> "CalibrationArtifact":
        """No calibration information: trust the classifier as-is.

        Large diagonal counts with zero smoothing give C ~= I, so the
        confusion-aware evidence reduces to the classifier's own vector.
        """
        n = len(class_names)
        counts = (np.eye(n) * 1e6).tolist()
        return cls(class_names=list(class_names), temperature=1.0,
                   confusion_counts=counts, smoothing=0.0,
                   split="none (identity fallback)")


def fit_calibration(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    class_names: Sequence[str],
    smoothing: float = 1.0,
    split_name: str = "validation",
    class_prior: Optional[Sequence[float]] = None,
    out_path: Optional[str | Path] = None,
) -> CalibrationArtifact:
    """Fit temperature + confusion matrix on the validation split.

    Returns the artefact and (optionally) writes it as JSON. Also records
    NLL / ECE / Brier before and after scaling so the effect of calibration is
    reported, not assumed.
    """
    if "test" in split_name.lower():
        raise ValueError(
            "Refusing to fit calibration on a test split. Use validation data."
        )
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != len(class_names):
        raise ValueError("val_logits must be (n_samples, n_classes)")

    p0 = softmax(logits, 1.0)
    T = fit_temperature(logits, labels)
    p1 = softmax(logits, T)
    counts = confusion_counts(labels, p1.argmax(axis=1), len(class_names))

    art = CalibrationArtifact(
        class_names=list(class_names),
        temperature=T,
        confusion_counts=counts.tolist(),
        smoothing=float(smoothing),
        split=split_name,
        n_samples=int(len(labels)),
        metrics={
            "nll_before": nll(p0, labels), "nll_after": nll(p1, labels),
            "ece_before": expected_calibration_error(p0, labels),
            "ece_after": expected_calibration_error(p1, labels),
            "brier_before": brier(p0, labels), "brier_after": brier(p1, labels),
        },
        class_prior=list(class_prior) if class_prior is not None else None,
    )
    if out_path is not None:
        art.save(out_path)
    return art
