"""
Value-of-information camera prioritisation (NOVELTY.md, contribution C4).

QUESTION: with a fixed monitoring budget, which unmonitored (or offline)
camera should be brought online next to most improve ROUTING DECISIONS?

PLANNER MODEL (preposterior analysis from the joint Monte Carlo)
---------------------------------------------------------------
Each unmonitored candidate camera c is attached to an "augmented" field with
its PRIOR posterior Dirichlet(alpha0), so its local risk r_c,s is uncertain in
every scenario s, and evidence replaces the background in its footprint
(coverage_weighted). For OD pair p and candidate route j, X_pj,s is the route
exposure in scenario s divided by the shortest-route length. Observing c is
approximated as learning r_c. With a linear regression of X on [1, r_c]
across the K scenarios (fitted values E[X | r_c]):

    EVPI_c = sum_p [ min_j mean_s X_pj,s  -  mean_s min_j E[X_pj | r_c,s] ]
             value of being able to switch route once r_c is known
    VR_c   = sum_p Var_s(E[X_pj* | r_c,s])
             expected reduction in the chosen route's posterior variance
             (law of total variance), j* = current best route

Regression-based estimation of partial EVPI from a probabilistic sample is an
established idea in health economics (e.g. work by Strong, Oakley and
co-authors on nonparametric-regression EVPPI -- VERIFY the exact reference
before citing). The linear form here is the simplest version; in-sample
fitted values are slightly optimistic by O(1/K), equally for all candidates.

The policy is ADAPTIVE and MYOPIC: after each pick, the camera's true
benchmark evidence is revealed, the real field is rebuilt, and the next pick
is scored from scratch. It is not an optimal multi-step policy.

EVALUATION (not circular): the planner's model is never used for scoring.
After each addition the REAL field (with revealed evidence) chooses routes,
which are scored on route posterior SD, UNKNOWN-route rate, realised exposure
on held-out incidents, and "regret" against the routes chosen with every
camera monitored. That regret measures DECISION CHANGE relative to full
information, not quality: it is negative whenever the full-information routes
happen to realise more exposure (seen on smoke data). The background prior is
fitted ONCE, on the initial monitored set, and held fixed across steps and
policies, so the curves compare evidence, not moving priors. Baselines: random, coverage (most currently-unobserved street
length in the kernel footprint), betweenness (most OD shortest paths through
the camera's node).

OUTAGE ROBUSTNESS: starting from all cameras monitored, drop a random share
of them and measure route stability (edge Jaccard against full information),
UNKNOWN rate, realised exposure and regret.
"""

from __future__ import annotations

import dataclasses
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import RiskConfig, UncertaintyConfig
from ..network.graph import RoadNetwork
from ..risk.field_variants import empirical_background_beta, rebackground
from ..risk.network_field import KernelCache, build_network_risk_field, field_from_posteriors
from ..routing.dijkstra import shortest_path
from ..routing.robust import lowest_cvar_within_detour, risk_averse_candidates
from .uncertainty_eval import realised_exposure

POLICIES = ("voi_evpi", "voi_var", "coverage", "betweenness", "random")


# ---------------------------------------------------------------------------
# Fields for a monitored subset
# ---------------------------------------------------------------------------


def field_for_monitored(network: RoadNetwork, detections, monitored: Sequence[str],
                        sensor, rcfg: RiskConfig, ucfg: UncertaintyConfig, now: float,
                        kernel_cache: Optional[KernelCache] = None,
                        background: str = "empirical", beta: Optional[tuple] = None):
    mon = set(monitored)
    dets = [d for d in detections if d.camera_id in mon]
    f = build_network_risk_field(network, dets, sensor, rcfg, ucfg, now=now,
                                 kernel_cache=kernel_cache)
    return rebackground(f, background, beta=beta)


def _fixed_beta(network, detections, monitored, sensor, rcfg, ucfg, now, kc) -> tuple:
    base = build_network_risk_field(
        network, [d for d in detections if d.camera_id in set(monitored)], sensor,
        rcfg, ucfg, now=now, kernel_cache=kc)
    return empirical_background_beta(base)


def augmented_field(field, candidates: Sequence[str]):
    """Planner's model: candidates attached with their PRIOR posterior."""
    posts = dict(field.posteriors)
    for c in candidates:
        if c in posts and not posts[c].is_observed:
            posts[c] = dataclasses.replace(posts[c], n_clips=1)  # pseudo-attached, alpha = alpha0
    ucfg = dataclasses.replace(field.ucfg, background="coverage_weighted")
    return field_from_posteriors(field.network, posts, field.cfg, ucfg,
                                 kappa=field.kappa, kernel_cache=field.kernel_cache,
                                 valuation_time=field.valuation_time)


# ---------------------------------------------------------------------------
# Decisions under a field
# ---------------------------------------------------------------------------


def decide(network: RoadNetwork, field, pairs: Sequence[Tuple[str, str]],
           detour_pct: float, alphas=(0.0, 0.5, 0.9), kappas=(0.0, 1.0),
           k_shortest: int = 2) -> List[Dict]:
    """For each pair: shortest route, admissible candidates, chosen route."""
    out = []
    for s, t in pairs:
        sp = shortest_path(network, s, t)
        if sp is None or sp.length_m <= 0:
            continue
        cands = risk_averse_candidates(network, field, s, t, alphas=alphas,
                                       kappas=kappas, k_shortest=k_shortest)
        budget = sp.length_m * (1 + detour_pct / 100.0) + 1e-6
        adm = [c for c in cands if c.length_m <= budget] or []
        pick = lowest_cvar_within_detour(cands, sp.length_m, detour_pct)
        chosen = pick.route if pick else sp
        out.append({"pair": (s, t), "shortest": sp, "candidates": [c.route for c in adm] or [sp],
                    "chosen": chosen,
                    "summary": pick.risk if pick else field.route_risk_summary(sp)})
    return out


def score_decisions(network: RoadNetwork, decisions: List[Dict], test_incidents,
                    reference: Optional[Dict[Tuple[str, str], object]] = None,
                    unknown_share: float = 0.5) -> Dict[str, float]:
    sd, unk, real, regret, unobs = [], [], [], [], []
    for d in decisions:
        r, sm = d["chosen"], d["summary"]
        km = max(r.length_m / 1000.0, 1e-9)
        sd.append(sm["std"] / km)
        unk.append(sm["unobserved_fraction"] >= unknown_share)
        unobs.append(sm["unobserved_fraction"])
        rp = realised_exposure(network, r, test_incidents)
        real.append(rp)
        if reference is not None and d["pair"] in reference:
            regret.append(rp - realised_exposure(network, reference[d["pair"]], test_incidents))
    return {"route_sd_per_km": float(np.mean(sd)) if sd else float("nan"),
            "unknown_rate": float(np.mean(unk)) if unk else float("nan"),
            "mean_unobserved_fraction": float(np.mean(unobs)) if unobs else float("nan"),
            "realised_per_km": float(np.mean(real)) if real else float("nan"),
            "regret_vs_full": float(np.mean(regret)) if regret else float("nan"),
            "n_pairs": len(decisions)}


# ---------------------------------------------------------------------------
# VoI scores
# ---------------------------------------------------------------------------


def voi_scores(aug, decisions: List[Dict], candidates: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """EVPI and variance-reduction score for each candidate camera."""
    K = aug.n_scenarios
    blocks, best_idx = [], []
    for d in decisions:
        L0 = d["shortest"].length_m
        X = np.stack([aug.route_samples(r.edge_indices, r.edge_lengths) / L0
                      for r in d["candidates"]])          # (R, K)
        blocks.append(X)
        best_idx.append(int(np.argmin(X.mean(axis=1))))
    Y = np.concatenate(blocks, axis=0).T                  # (K, sum R)
    sizes = [b.shape[0] for b in blocks]
    v_now = sum(float(b.mean(axis=1).min()) for b in blocks)
    out: Dict[str, Dict[str, float]] = {}
    for c in candidates:
        z = aug._R.get(c)
        if z is None:
            out[c] = {"evpi": 0.0, "var_reduction": 0.0}
            continue
        Z = np.column_stack([np.ones(K), z.astype(np.float64)])
        B, *_ = np.linalg.lstsq(Z, Y, rcond=None)
        F = Z @ B                                         # (K, sum R)
        v_info, vr, pos = 0.0, 0.0, 0
        for size, bi in zip(sizes, best_idx):
            Fp = F[:, pos:pos + size]
            v_info += float(Fp.min(axis=1).mean())
            vr += float(Fp[:, bi].var())
            pos += size
        out[c] = {"evpi": max(0.0, v_now - v_info), "var_reduction": vr}
    return out


def betweenness_counts(network: RoadNetwork, pairs) -> Dict[str, int]:
    cnt: Dict[str, int] = {}
    for s, t in pairs:
        sp = shortest_path(network, s, t)
        if sp is None:
            continue
        for n in sp.nodes:
            cnt[n] = cnt.get(n, 0) + 1
    return cnt


def coverage_gain(field, candidates: Sequence[str]) -> Dict[str, float]:
    L = np.array([e.length_m for e in field.network.edges])
    unobs = ~field._observed
    out = {}
    for c in candidates:
        idx, w = field.kernel_cache.get(c)
        out[c] = float(np.sum(w * L[idx] * unobs[idx]))
    return out


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def run_selection(network: RoadNetwork, bm, sensor, pairs, initial_monitored: Sequence[str],
                  budget: int, rcfg: RiskConfig, ucfg: UncertaintyConfig,
                  policies: Sequence[str] = POLICIES, detour_pct: float = 25.0,
                  n_random: int = 3, seed: int = 0) -> Dict[str, object]:
    now = bm.meta["t_split"]
    kc = KernelCache(network, rcfg, ucfg.distance)
    all_ids = [c.id for c in bm.cameras]
    # One background prior for every step and policy, fitted on the INITIAL
    # monitored cameras only (no information from cameras not yet chosen).
    beta = _fixed_beta(network, bm.detections, initial_monitored, sensor, rcfg, ucfg, now, kc)
    full_field = field_for_monitored(network, bm.detections, all_ids, sensor, rcfg, ucfg,
                                     now, kc, beta=beta)
    full = decide(network, full_field, pairs, detour_pct)
    reference = {d["pair"]: d["chosen"] for d in full}
    btw = betweenness_counts(network, pairs)
    results: Dict[str, object] = {
        "full_information": score_decisions(network, full, bm.test_incidents, reference),
        "initial_monitored": len(initial_monitored), "budget": budget,
        "background_beta": list(beta), "curves": {}}

    runs = [(p, 0) for p in policies if p != "random"]
    if "random" in policies:
        runs += [("random", k) for k in range(n_random)]
    for policy, rep in runs:
        rng = random.Random(seed * 1000 + rep)
        mon = list(initial_monitored)
        curve, picks = [], []
        for step in range(budget + 1):
            fld = field_for_monitored(network, bm.detections, mon, sensor, rcfg, ucfg, now,
                                      kc, beta=beta)
            dec = decide(network, fld, pairs, detour_pct)
            curve.append({"n_added": step, **score_decisions(network, dec, bm.test_incidents,
                                                              reference)})
            if step == budget:
                break
            cand = [c for c in all_ids if c not in set(mon)]
            if not cand:
                break
            if policy.startswith("voi"):
                sc = voi_scores(augmented_field(fld, cand), dec, cand)
                key = "evpi" if policy == "voi_evpi" else "var_reduction"
                cov = coverage_gain(fld, cand)  # tie-break
                pick = max(cand, key=lambda c: (sc[c][key], cov[c]))
            elif policy == "coverage":
                cov = coverage_gain(fld, cand)
                pick = max(cand, key=lambda c: cov[c])
            elif policy == "betweenness":
                cov = coverage_gain(fld, cand)
                pick = max(cand, key=lambda c: (btw.get(network.cameras[c].node_id, 0), cov[c]))
            else:
                pick = rng.choice(cand)
            mon.append(pick)
            picks.append(pick)
        name = policy if policy != "random" else f"random#{rep}"
        results["curves"][name] = {"curve": curve, "picks": picks}
    # Mean random curve
    rk = [k for k in results["curves"] if k.startswith("random#")]
    if rk:
        steps = len(results["curves"][rk[0]]["curve"])
        mean_curve = []
        for i in range(steps):
            row = {"n_added": i}
            for m in ("route_sd_per_km", "unknown_rate", "realised_per_km", "regret_vs_full",
                      "mean_unobserved_fraction"):
                row[m] = float(np.mean([results["curves"][k]["curve"][i][m] for k in rk]))
            mean_curve.append(row)
        results["curves"]["random_mean"] = {"curve": mean_curve, "picks": []}
    return results


def run_outage(network: RoadNetwork, bm, sensor, pairs, rcfg: RiskConfig,
               ucfg: UncertaintyConfig, fractions=(0.1, 0.2, 0.3, 0.4, 0.5),
               n_draws: int = 5, detour_pct: float = 25.0, seed: int = 0) -> Dict[str, object]:
    now = bm.meta["t_split"]
    kc = KernelCache(network, rcfg, ucfg.distance)
    all_ids = [c.id for c in bm.cameras]
    beta = _fixed_beta(network, bm.detections, all_ids, sensor, rcfg, ucfg, now, kc)
    full = decide(network, field_for_monitored(network, bm.detections, all_ids, sensor,
                                               rcfg, ucfg, now, kc, beta=beta),
                  pairs, detour_pct)
    reference = {d["pair"]: d["chosen"] for d in full}
    out: Dict[str, object] = {"full": score_decisions(network, full, bm.test_incidents, reference)}
    rng = random.Random(seed)
    rows = []
    for f in fractions:
        draws = []
        for _ in range(n_draws):
            keep = [c for c in all_ids if rng.random() >= f]
            if len(keep) < 2:
                continue
            dec = decide(network, field_for_monitored(network, bm.detections, keep, sensor,
                                                      rcfg, ucfg, now, kc, beta=beta),
                         pairs, detour_pct)
            jac = []
            for d in dec:
                a, b = set(d["chosen"].edge_indices), set(reference[d["pair"]].edge_indices)
                jac.append(len(a & b) / len(a | b) if a | b else 1.0)
            sc = score_decisions(network, dec, bm.test_incidents, reference)
            sc["route_jaccard_vs_full"] = float(np.mean(jac)) if jac else float("nan")
            sc["same_route_rate"] = float(np.mean([j == 1.0 for j in jac])) if jac else float("nan")
            draws.append(sc)
        if draws:
            rows.append({"dropped_fraction": f, **{k: float(np.mean([d[k] for d in draws]))
                                                   for k in draws[0]}})
    out["curve"] = rows
    return out
