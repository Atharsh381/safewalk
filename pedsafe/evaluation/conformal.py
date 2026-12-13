"""
Route-level conformal intervals with rolling-origin validation (NOVELTY.md, C6).

The Monte Carlo q10-q90 route interval is model-based: nothing guarantees
that 80% of realised route exposures fall inside it. This module checks and
repairs that, AT THE ROUTE LEVEL. Scores are computed on whole routes, so no
union bound from segment-level coverage is needed (the concern raised for
segment-level conformal methods does not apply).

    score_i = |y_i - s * mean_i| / max(s * sd_i, eps)        normalised residual
    split conformal at window w: q = conformal quantile of scores from
                                 windows < w, interval s*mean +/- q*s*sd
    adaptive (ACI-style): the miscoverage level alpha_w is updated after each
                          window, alpha_{w+1} = alpha_w + gamma (alpha - err_w)

Adaptive conformal inference with this update rule is due to Gibbs and
Candes (NeurIPS 2021, "Adaptive Conformal Inference Under Distribution
Shift") -- VERIFY the citation. Here each window contains many OD pairs, so
err_w is the window's miscoverage RATE rather than a 0/1 error; state that.

ASSUMPTIONS TO STATE: split conformal needs exchangeable windows; crime is
not exchangeable over time (seasonality, trends), which is exactly why the
rolling-origin and adaptive variants are reported. Predictions are made once,
at the end of the evidence period, so later windows also test staleness.
The scale s (risk-metres -> incidents per window) is fitted on window 0 only,
which is then not scored.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split-conformal quantile: the ceil((n+1)(1-alpha))-th
    smallest score (inf if there are too few scores)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


def normalised_scores(y, mean, sd, scale: float, eps: float = 1e-9) -> np.ndarray:
    y, mean, sd = (np.asarray(v, float) for v in (y, mean, sd))
    return np.abs(y - scale * mean) / np.maximum(scale * sd, eps)


def rolling_route_conformal(windows: List[Dict[str, np.ndarray]], alpha: float = 0.2,
                            gamma: float = 0.05) -> Dict[str, object]:
    """windows[w] = {"mean","sd","q10","q90","y"} arrays over OD pairs (same
    predictions every window, realised exposure y differing by window).
    Window 0 fits the scale and seeds the calibration set; 1.. are scored."""
    if len(windows) < 3:
        raise ValueError("need at least 3 windows (1 to fit, >= 2 to score)")
    w0 = windows[0]
    x, y0 = np.asarray(w0["mean"], float), np.asarray(w0["y"], float)
    scale = float(x @ y0 / (x @ x)) if x @ x > 0 else 0.0
    cal: List[float] = normalised_scores(w0["y"], w0["mean"], w0["sd"], scale).tolist()
    a_t = alpha
    rows = []
    for w, win in enumerate(windows[1:], start=1):
        y = np.asarray(win["y"], float)
        m = scale * np.asarray(win["mean"], float)
        sd = scale * np.asarray(win["sd"], float)
        lo_mc, hi_mc = scale * np.asarray(win["q10"]), scale * np.asarray(win["q90"])
        q_split = conformal_quantile(cal, alpha)
        q_aci = conformal_quantile(cal, float(np.clip(a_t, 1e-3, 0.999)))
        res = {"window": w, "n": int(len(y))}
        for name, lo, hi in (
            ("monte_carlo", lo_mc, hi_mc),
            ("split_conformal", np.maximum(0.0, m - q_split * sd), m + q_split * sd),
            ("adaptive_conformal", np.maximum(0.0, m - q_aci * sd), m + q_aci * sd),
        ):
            inside = (y >= lo) & (y <= hi)
            res[f"{name}_coverage"] = float(inside.mean())
            res[f"{name}_width"] = float(np.mean(hi - lo)) if np.all(np.isfinite(hi)) \
                else float("inf")
        err = 1.0 - res["adaptive_conformal_coverage"]
        res["aci_alpha_used"] = float(a_t)
        a_t = a_t + gamma * (alpha - err)
        rows.append(res)
        cal.extend(normalised_scores(y, win["mean"], win["sd"], scale).tolist())
    summary = {k: float(np.mean([r[k] for r in rows]))
               for k in rows[0] if k.endswith("_coverage") or k.endswith("_width")}
    summary["nominal_coverage"] = 1.0 - alpha
    return {"scale": scale, "windows": rows, "summary": summary}
