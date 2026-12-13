"""
Does the risk score actually predict crime?

--------------------------------------------------------------------------
WHY NOT SILHOUETTE SCORE / THE ELBOW METHOD
--------------------------------------------------------------------------
The obvious move for evaluating an unsupervised risk model is to cluster the
crime locations with K-means and report a silhouette score. It is common in
student projects and it is close to worthless here, for a specific reason:

    Silhouette measures how tightly points group in space. It says nothing
    about whether the resulting scores PREDICT ANYTHING.

You can get a beautiful silhouette score from clustering noise. The elbow
method tells you how many clusters the geometry suggests, not whether those
clusters mean anything about danger. Neither answers the only question a
pedestrian cares about: if this system calls a street risky, is crime actually
more likely there?

--------------------------------------------------------------------------
WHAT WE DO INSTEAD: PREDICT THE FUTURE, THEN CHECK
--------------------------------------------------------------------------
Split the detection stream in time. Build the risk field using ONLY the
earlier period, then test it against the crimes that happened in the later
period, which the model has never seen. This is exactly how operational crime
forecasting is evaluated, and it produces numbers that mean something.

Three metrics, each answering a different question:

  AUC  -- "Pick a camera that saw crime in the holdout period and one that did
          not. How often does the model score the first one higher?"
          0.5 is a coin flip. Above 0.7 is a genuinely useful signal.
          Computed by rank comparison, so it is unaffected by the scale or
          calibration of the risk values -- only their ORDER matters, which is
          also all the router uses.

  PAI  -- Predictive Accuracy Index, the standard measure in crime forecasting.
              PAI = (share of crimes captured) / (share of area flagged)
          Flag the riskiest 10% of the city's street length: if 40% of future
          crime happens there, PAI = 4. A PAI of 1 means the model is no
          better than flagging streets at random. This is the metric that
          accounts for the fact that flagging EVERYTHING would trivially
          capture every crime.

  Hit rate at top-k% -- the raw share of future crime falling inside the
          riskiest k% of street length. Less rigorous than PAI but immediately
          interpretable, and worth reporting alongside it.

A PERSISTENCE BASELINE IS ALWAYS INCLUDED. The comparison that matters is not
"is the model better than random" (a low bar) but "is it better than the
trivial alternative of just counting past incidents with no severity
weighting, no time decay and no spatial spreading". If the full model cannot
beat that, its complexity is not earning its keep, and the honest thing is to
report so.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..config import RiskConfig
from ..network.graph import RoadNetwork
from ..risk.scoring import (
    Detection,
    RiskField,
    build_risk_field,
    compute_camera_risks,
)

_SECONDS_PER_DAY = 86_400.0


@dataclass
class RiskEvaluation:
    auc: float
    auc_baseline: float
    pai: Dict[int, float]  # top-k% -> PAI
    hit_rate: Dict[int, float]  # top-k% -> share of future crime captured
    n_train_detections: int
    n_holdout_crimes: int
    n_positive_cameras: int
    n_negative_cameras: int
    cutoff_timestamp: float
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "auc": round(self.auc, 4),
            "auc_persistence_baseline": round(self.auc_baseline, 4),
            "pai_by_topk_pct": {str(k): round(v, 3) for k, v in self.pai.items()},
            "hit_rate_by_topk_pct": {
                str(k): round(v, 4) for k, v in self.hit_rate.items()
            },
            "n_train_detections": self.n_train_detections,
            "n_holdout_crimes": self.n_holdout_crimes,
            "n_positive_cameras": self.n_positive_cameras,
            "n_negative_cameras": self.n_negative_cameras,
            "cutoff_timestamp": self.cutoff_timestamp,
            "notes": self.notes,
        }

    def report(self) -> str:
        lines = [
            "RISK MODEL EVALUATION (temporal hold-out)",
            "=" * 42,
            f"  trained on   : {self.n_train_detections:,} detection rows "
            f"before the cutoff",
            f"  tested on    : {self.n_holdout_crimes:,} crimes after it",
            f"  cameras      : {self.n_positive_cameras} saw crime in the "
            f"holdout, {self.n_negative_cameras} did not",
            "",
            f"  AUC                    {self.auc:.3f}   "
            f"(0.5 = coin flip, higher is better)",
            f"  AUC, persistence base  {self.auc_baseline:.3f}   "
            f"(raw incident count, no severity/decay/spread)",
            "",
            "  Predictive Accuracy Index (PAI = crime captured / area flagged;"
            " 1.0 = random):",
        ]
        for k in sorted(self.pai):
            lines.append(
                f"    top {k:>2d}% of street length  PAI {self.pai[k]:>5.2f}   "
                f"captures {self.hit_rate[k]:>6.1%} of future crime"
            )
        if self.notes:
            lines.append("")
            for n in self.notes:
                lines.append(f"  note: {n}")
        return "\n".join(lines)


def _rank_auc(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    """AUC via the Mann-Whitney U statistic, with ties counted as half.

    AUC is exactly "the probability a random positive outranks a random
    negative". Computing it by rank rather than by sweeping a threshold makes
    that definition explicit and handles ties correctly, which matters here
    because many quiet cameras share a risk of essentially zero.
    """
    if not scores_pos or not scores_neg:
        return float("nan")
    wins = 0.0
    for p in scores_pos:
        for n in scores_neg:
            if p > n:
                wins += 1.0
            elif abs(p - n) < 1e-12:
                wins += 0.5
    return wins / (len(scores_pos) * len(scores_neg))


def evaluate_risk_model(
    network: RoadNetwork,
    detections: Sequence[Detection],
    cfg: Optional[RiskConfig] = None,
    holdout_days: float = 7.0,
    topk_percents: Sequence[int] = (5, 10, 20, 30),
    now: Optional[float] = None,
) -> RiskEvaluation:
    """Train the risk field on the past, test it against the future."""
    cfg = cfg or RiskConfig()
    if not detections:
        raise ValueError("No detections to evaluate")

    latest = max(d.timestamp for d in detections)
    now = now if now is not None else latest
    cutoff = now - holdout_days * _SECONDS_PER_DAY

    train = [d for d in detections if d.timestamp <= cutoff]
    holdout = [d for d in detections if d.timestamp > cutoff and d.is_crime]

    notes: List[str] = []
    if not train:
        raise ValueError(
            f"No detections before the cutoff. Reduce holdout_days "
            f"(currently {holdout_days})."
        )
    if not holdout:
        raise ValueError(
            f"No crimes in the last {holdout_days} days to test against. "
            "Increase holdout_days or use a longer detection stream."
        )

    # Evaluate the model AS IT WOULD HAVE BEEN at the cutoff: `now=cutoff`
    # ensures time decay is measured from that moment, not from today. Using
    # today would leak the length of the holdout window into the decay.
    field_model = build_risk_field(network, train, cfg, now=cutoff)

    # -- persistence baseline ---------------------------------------------
    # Raw crime counts: no severity weighting, no time decay, no spatial
    # spreading. Everything the real model adds, stripped away.
    counts: Dict[str, float] = {c: 0.0 for c in network.cameras}
    for d in train:
        if d.is_crime:
            counts[d.camera_id] = counts.get(d.camera_id, 0.0) + d.count

    # -- ground truth ------------------------------------------------------
    future_by_camera: Dict[str, int] = {c: 0 for c in network.cameras}
    for d in holdout:
        if d.camera_id in future_by_camera:
            future_by_camera[d.camera_id] += d.count

    pos = [c for c, n in future_by_camera.items() if n > 0]
    neg = [c for c, n in future_by_camera.items() if n == 0]

    if not pos or not neg:
        notes.append(
            "AUC is undefined: every camera is on the same side of the "
            "holdout split. Use a longer stream or a shorter holdout."
        )
        auc = float("nan")
        auc_base = float("nan")
    else:
        model_scores = {
            c: field_model.camera_risks[c].risk
            if c in field_model.camera_risks else 0.0
            for c in network.cameras
        }
        auc = _rank_auc([model_scores[c] for c in pos],
                        [model_scores[c] for c in neg])
        auc_base = _rank_auc([counts.get(c, 0.0) for c in pos],
                             [counts.get(c, 0.0) for c in neg])

    # -- PAI and hit rate --------------------------------------------------
    # Rank street segments by predicted risk, take the top k% BY LENGTH (not
    # by segment count -- a hundred short alleys are not the same amount of
    # city as a hundred long boulevards), and measure how much future crime
    # falls inside.
    edge_risks = [
        (i, field_model.edge_risk(i), network.edges[i].length_m)
        for i in range(len(network.edges))
    ]
    edge_risks.sort(key=lambda t: -t[1])
    total_length = sum(L for _, _, L in edge_risks) or 1.0

    # Attribute each future crime to its nearest street segment.
    crime_edge: Dict[int, int] = {}
    for d in holdout:
        cam = network.cameras.get(d.camera_id)
        if cam is None:
            continue
        idx = _nearest_edge_index(network, cam.x, cam.y)
        crime_edge[idx] = crime_edge.get(idx, 0) + d.count
    total_future = sum(crime_edge.values()) or 1

    pai: Dict[int, float] = {}
    hit: Dict[int, float] = {}
    for k in topk_percents:
        budget = total_length * k / 100.0
        used, captured = 0.0, 0
        for idx, _r, L in edge_risks:
            if used >= budget:
                break
            used += L
            captured += crime_edge.get(idx, 0)
        area_share = used / total_length
        crime_share = captured / total_future
        hit[k] = crime_share
        pai[k] = crime_share / area_share if area_share > 0 else 0.0

    return RiskEvaluation(
        auc=auc,
        auc_baseline=auc_base,
        pai=pai,
        hit_rate=hit,
        n_train_detections=len(train),
        n_holdout_crimes=sum(d.count for d in holdout),
        n_positive_cameras=len(pos),
        n_negative_cameras=len(neg),
        cutoff_timestamp=cutoff,
        notes=notes,
    )


def _nearest_edge_index(network: RoadNetwork, x: float, y: float) -> int:
    """Index of the street segment whose midpoint is closest to a point."""
    best_i, best_d = 0, float("inf")
    for i, e in enumerate(network.edges):
        mx, my = network.edge_midpoint(e)
        d = (mx - x) ** 2 + (my - y) ** 2
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def sensitivity_analysis(
    network: RoadNetwork,
    detections: Sequence[Detection],
    base_cfg: Optional[RiskConfig] = None,
    half_lives: Sequence[float] = (1.0, 3.0, 7.0, 14.0, 30.0),
    sigmas: Sequence[float] = (75.0, 110.0, 150.0, 220.0, 320.0),
    holdout_days: float = 7.0,
) -> List[Dict]:
    """Sweep the two parameters the risk model is most sensitive to.

    The half-life and the spatial influence radius are judgement calls, and a
    reviewer is entitled to ask what happens if they were chosen differently.
    Answering with a sweep -- rather than an assertion that the defaults are
    reasonable -- is the difference between a tuned model and a lucky one. If
    predictive AUC barely moves across the sweep, the model is robust and you
    can say so; if it swings wildly, the defaults need justifying with data.
    """
    base_cfg = base_cfg or RiskConfig()
    rows: List[Dict] = []
    from dataclasses import replace

    for hl in half_lives:
        for sg in sigmas:
            cfg = replace(base_cfg, half_life_days=hl, influence_sigma_m=sg)
            try:
                res = evaluate_risk_model(
                    network, detections, cfg, holdout_days=holdout_days
                )
                rows.append(
                    {
                        "half_life_days": hl,
                        "influence_sigma_m": sg,
                        "auc": res.auc,
                        "pai_10": res.pai.get(10, float("nan")),
                    }
                )
            except ValueError:
                continue
    return rows


def save_evaluation(path: str | Path, result: RiskEvaluation) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result.to_dict(), indent=2))
    return p
