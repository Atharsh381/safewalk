"""Learn PedSafe's factor weights from REAL human perceived-safety ratings (Streetception, 751 streets).

Input per street: five factor values coded from the raters' own written reasons (build_demo_audits.py) and the
mean perceived-safety rating (1-5 -> 0..1).  Unknown factor = 0.5 plus a "known" indicator.

Models (5-fold cross-validation, repeated 5x with different splits, identical folds for every model):
  mean      : predicts the training mean (floor)
  expert    : current PedSafe weights (Safetipin-based), restricted to these 5 factors, + linear calibration
  nnls      : non-negative least squares on the 5 factors (interpretable weights)
  blend     : 0.5 * expert shares + 0.5 * NNLS shares (expert prior shrunk toward the data) + calibration
  mlp       : NumPy neural network 10 -> 16 (ReLU) -> 1, Adam, L2, early stopping on an inner split

Output: app_live/learned_weights.json (metrics, learned shares, the deployed day/night weights).
Deployed weights = blend, so the score stays explainable (a weighted sum) while following the data.
Daytime keeps the expert's small lighting weight (ratings can't tell us about daylight vs dark); the other
four daytime factors, and all five at night, are re-split by the blended shares. CCTV, police, 24x7 help and
transit are not in the dataset and keep their expert weights.
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app_live.scoring import EXPERT_WEIGHTS_DAY as WEIGHTS_DAY, EXPERT_WEIGHTS_NIGHT as WEIGHTS_NIGHT  # noqa: E402  (expert prior)

F5 = ["light", "walk", "people", "open", "traffic"]
OUT = ROOT / "app_live" / "learned_weights.json"
SEED = 7


def load():
    d = json.loads((ROOT / "app_live" / "static" / "demo_audits.json").read_text())["audits"]
    X = np.array([[a["f"][k] if a["f"][k] is not None else 0.5 for k in F5] for a in d])
    K = np.array([[a["f"][k] is not None for k in F5] for a in d], dtype=float)
    y = np.array([a["safety"] for a in d])
    w = np.array([a["raters"] for a in d], dtype=float)        # more raters -> more reliable mean
    return X, K, y, w


def calib(p, y, w):                                             # weighted linear calibration a*p + b
    A = np.c_[p, np.ones_like(p)] * np.sqrt(w)[:, None]
    a, b = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
    return lambda q: a * q + b


def nnls_shares(X, y, w):
    Xc = X - np.average(X, axis=0, weights=w); yc = y - np.average(y, weights=w)
    coef, _ = nnls(Xc * np.sqrt(w)[:, None], yc * np.sqrt(w))
    return coef / coef.sum() if coef.sum() > 0 else np.full(5, 0.2)


EXPERT = np.array([WEIGHTS_NIGHT[k] for k in F5]); EXPERT = EXPERT / EXPERT.sum()


class MLP:
    def __init__(self, n_in, h=16, l2=1e-3, lr=0.01, epochs=600, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, np.sqrt(2 / n_in), (n_in, h)); self.b1 = np.zeros(h)
        self.W2 = r.normal(0, np.sqrt(1 / h), (h, 1)); self.b2 = np.zeros(1)
        self.l2, self.lr, self.epochs, self.seed = l2, lr, epochs, seed

    def _fwd(self, X):
        z = X @ self.W1 + self.b1; a = np.maximum(z, 0)
        return z, a, (a @ self.W2 + self.b2).ravel()

    def fit(self, X, y, w):
        r = np.random.default_rng(self.seed); idx = r.permutation(len(X)); cut = int(0.85 * len(X))
        tr, va = idx[:cut], idx[cut:]
        params = [self.W1, self.b1, self.W2, self.b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        best, keep, wait, t = 1e9, None, 0, 0
        ww = w[tr] / w[tr].mean()
        for ep in range(self.epochs):
            z, a, p = self._fwd(X[tr]); e = (p - y[tr]) * ww / len(tr)        # weighted MSE gradient
            gW2 = a.T @ e[:, None] + self.l2 * self.W2; gb2 = np.array([e.sum()])
            da = e[:, None] @ self.W2.T * (z > 0)
            gW1 = X[tr].T @ da + self.l2 * self.W1; gb1 = da.sum(0)
            t += 1
            for i, g in enumerate([gW1, gb1, gW2, gb2]):                       # Adam
                m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g
                params[i] -= self.lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            vl = np.average((self._fwd(X[va])[2] - y[va]) ** 2, weights=w[va])
            if vl < best - 1e-6:
                best, keep, wait = vl, [p.copy() for p in params], 0
            else:
                wait += 1
                if wait > 60:
                    break
        self.W1, self.b1, self.W2, self.b2 = keep
        return self

    def predict(self, X):
        return self._fwd(X)[2]


def metrics(p, y, w):
    p = np.clip(p, 0, 1)
    rmse = float(np.sqrt(np.average((p - y) ** 2, weights=w))); mae = float(np.average(np.abs(p - y), weights=w))
    ss = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    r2 = float(1 - np.average((p - y) ** 2, weights=w) / ss)
    rp, ry = np.argsort(np.argsort(p)), np.argsort(np.argsort(y)); rho = float(np.corrcoef(rp, ry)[0, 1])
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": rho}


def cross_validate(X, K, y, w, folds=5, repeats=5):
    XK = np.c_[X, K]
    res = {m: [] for m in ("mean", "expert", "nnls", "blend", "mlp")}
    for rep in range(repeats):
        idx = np.random.default_rng(SEED + rep).permutation(len(y)); parts = np.array_split(idx, folds)
        for k in range(folds):
            te = parts[k]; tr = np.concatenate([parts[j] for j in range(folds) if j != k])
            mu = np.average(y[tr], weights=w[tr])
            res["mean"].append(metrics(np.full(len(te), mu), y[te], w[te]))
            ex = X @ EXPERT; c = calib(ex[tr], y[tr], w[tr]); res["expert"].append(metrics(c(ex[te]), y[te], w[te]))
            s = nnls_shares(X[tr], y[tr], w[tr]); q = X @ s; c = calib(q[tr], y[tr], w[tr]); res["nnls"].append(metrics(c(q[te]), y[te], w[te]))
            b = 0.5 * EXPERT + 0.5 * s; q = X @ b; c = calib(q[tr], y[tr], w[tr]); res["blend"].append(metrics(c(q[te]), y[te], w[te]))
            net = MLP(XK.shape[1], seed=rep * 10 + k).fit(XK[tr], y[tr], w[tr]); res["mlp"].append(metrics(net.predict(XK[te]), y[te], w[te]))
    out = {"paired_vs_expert": {}}
    for m in ("nnls", "blend", "mlp"):                         # same folds -> paired comparison
        d = np.array([a["r2"] - b["r2"] for a, b in zip(res[m], res["expert"])])
        out["paired_vs_expert"][m] = {"r2_gain_mean": round(float(d.mean()), 4), "r2_gain_sd": round(float(d.std(ddof=1)), 4),
                                      "folds_better": int((d > 0).sum()), "folds": int(len(d)),
                                      "t": round(float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), 2)}
    for m, rows in res.items():
        out[m] = {k: {"mean": round(float(np.mean([r[k] for r in rows])), 4), "sd": round(float(np.std([r[k] for r in rows])), 4)} for k in rows[0]}
    return out


def deployed(blend_shares):
    """Day: keep expert lighting weight, re-split the other four by the blended shares (renormalised).
    Night: re-split all five. Other factors untouched; every weight set still sums to 1."""
    sh = dict(zip(F5, blend_shares))
    day, night = dict(WEIGHTS_DAY), dict(WEIGHTS_NIGHT)
    m4 = sum(WEIGHTS_DAY[k] for k in F5[1:]); s4 = sum(sh[k] for k in F5[1:])
    for k in F5[1:]:
        day[k] = round(float(m4 * sh[k] / s4), 4)
    m5 = sum(WEIGHTS_NIGHT[k] for k in F5)
    for k in F5:
        night[k] = round(float(m5 * sh[k]), 4)
    return day, night


def main():
    X, K, y, w = load()
    cv = cross_validate(X, K, y, w)
    s = nnls_shares(X, y, w); blend = 0.5 * EXPERT + 0.5 * s
    day, night = deployed(blend)
    out = {"source": "Streetception perceived-safety ratings (Milias et al., AGILE 2023; zenodo 7712811; MIT)",
           "n_streets": int(len(y)), "n_ratings": int(w.sum()), "factors": F5,
           "cv": {"folds": 5, "repeats": 5, "results": cv},
           "shares": {"expert": dict(zip(F5, np.round(EXPERT, 4).tolist())), "learned_nnls": dict(zip(F5, np.round(s, 4).tolist())),
                      "blend": dict(zip(F5, np.round(blend, 4).tolist()))},
           "weights_day": day, "weights_night": night,
           "note": "Factor values come from coding the raters' written reasons, so this measures which factors people "
                   "cite as driving their safety judgement. It is not yet a validation of map-derived scores."}
    OUT.write_text(json.dumps(out, indent=1))
    print(f"{'model':8} {'RMSE':>14} {'MAE':>14} {'R2':>14} {'Spearman':>14}")
    print("paired vs expert:", cv["paired_vs_expert"])
    for m, r in cv.items():
        if m == "paired_vs_expert":
            continue
        print(f"{m:8} " + " ".join(f"{r[k]['mean']:7.3f}±{r[k]['sd']:.3f}" for k in ("rmse", "mae", "r2", "spearman")))
    print("shares", out["shares"]); print("day", day, round(sum(day.values()), 4)); print("night", night, round(sum(night.values()), 4))


if __name__ == "__main__":
    main()
