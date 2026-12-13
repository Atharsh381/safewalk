#!/usr/bin/env python3
"""
Turn E1's raw results into findings: statistics with 95% intervals (bootstrap
over camera layouts), figures, LaTeX tables and number macros for the paper.

    python experiments/e1_error_propagation/analyze.py

Writes results/summary.json, results/summary.md, figures to paper/figures/
and tables + macros to paper/tables/. Every number the paper quotes comes
from here, so re-running the experiment updates the paper.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = HERE / "results"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"

ORDER = ["BLIND", "SHUF", "D@0.6", "D@0.7", "D@0.8", "D@0.9"]
LABEL = {"BLIND": "Camera-blind", "SHUF": "Shuffled evidence", "D@0.6": "Detector, $\\tau$=0.6",
         "D@0.7": "Detector, $\\tau$=0.7", "D@0.8": "Detector, $\\tau$=0.8", "D@0.9": "Detector, $\\tau$=0.9"}
PLAIN = {k: v.replace("$\\tau$", "t") for k, v in LABEL.items()}
OUTCOMES = ["correct_none", "same_detour", "false_detour", "missed_detour", "wrong_detour"]


def load():
    with open(RES / "per_pair.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("layout", "pair"):
            r[k] = int(r[k])
        for k in ("len_shortest", "len_route", "true_exp_shortest", "true_exp_route",
                  "true_exp_oracle", "claimed_reduction_pct"):
            r[k] = float(r[k])
        for k in ("is_shortest", "oracle_is_shortest", "same_as_oracle"):
            r[k] = r[k] == "True"
    with open(RES / "per_camera.csv") as fh:
        cams = list(csv.DictReader(fh))
    audit = json.loads((RES / "video_audit.json").read_text())
    meta = json.loads((RES / "run_meta.json").read_text())
    return rows, cams, audit, meta


def outcome(r):
    if r["is_shortest"] and r["oracle_is_shortest"]:
        return "correct_none"
    if r["is_shortest"]:
        return "missed_detour"
    if r["oracle_is_shortest"]:
        return "false_detour"
    return "same_detour" if r["same_as_oracle"] else "wrong_detour"


def per_layout_metrics(rows):
    """{(kind, cond): {layout: metrics}}"""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["condition"], r["layout"])].append(r)
    out = defaultdict(dict)
    for (kind, cond, lay), rs in groups.items():
        n = len(rs)
        m = {"n": n}
        for o in OUTCOMES:
            m[o] = sum(outcome(r) == o for r in rs) / n
        m["agree"] = sum(r["same_as_oracle"] for r in rs) / n
        gain = sum(r["true_exp_shortest"] - r["true_exp_route"] for r in rs)
        best = sum(r["true_exp_shortest"] - r["true_exp_oracle"] for r in rs)
        m["captured"] = gain / best if best > 1e-9 else float("nan")
        m["realised_pct"] = float(np.mean([100 * (r["true_exp_shortest"] - r["true_exp_route"])
                                           / r["true_exp_shortest"] for r in rs]))
        m["oracle_pct"] = float(np.mean([100 * (r["true_exp_shortest"] - r["true_exp_oracle"])
                                         / r["true_exp_shortest"] for r in rs]))
        det = [r for r in rs if not r["is_shortest"]]
        m["detour_share"] = len(det) / n
        if det:
            m["claimed_on_detours"] = float(np.mean([r["claimed_reduction_pct"] for r in det]))
            m["realised_on_detours"] = float(np.mean([100 * (r["true_exp_shortest"] - r["true_exp_route"])
                                                      / r["true_exp_shortest"] for r in det]))
            m["extra_m_on_detours"] = float(np.mean([r["len_route"] - r["len_shortest"] for r in det]))
            claims = [r for r in det if r["claimed_reduction_pct"] >= 5]
            m["false_claim_rate"] = (sum(100 * (r["true_exp_shortest"] - r["true_exp_route"])
                                         / r["true_exp_shortest"] < 1 for r in claims) / len(claims)
                                     if claims else float("nan"))
        out[(kind, cond)][lay] = m
    return out


def boot(values, n=4000, seed=0):
    v = np.array([x for x in values if x == x])
    if len(v) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(pl):
    s = defaultdict(dict)
    for (kind, cond), lays in pl.items():
        keys = set().union(*[set(m) for m in lays.values()]) - {"n"}
        s[kind][cond] = {k: boot([m.get(k, float("nan")) for m in lays.values()]) for k in keys}
        s[kind][cond]["n_pairs"] = sum(m["n"] for m in lays.values())
        s[kind][cond]["n_layouts"] = len(lays)
    return s


def camera_metrics(cams):
    by = defaultdict(dict)
    for c in cams:
        if c["layout"] == "0":
            by[c["condition"]][c["video_camera"]] = (float(c["risk"]), c["true_class"])
    from scipy.stats import spearmanr

    O = by["O"]
    out = {}
    for cond in ["D@0.6", "D@0.7", "D@0.8", "D@0.9"]:
        D = by[cond]
        vids = sorted(O)
        hd = {v for v in vids if D[v][0] > 0.25}
        ho = {v for v in vids if O[v][0] > 0.25}
        tp = len(hd & ho)
        rho = spearmanr([D[v][0] for v in vids], [O[v][0] for v in vids]).statistic
        out[cond] = {"hotspots_detector": len(hd), "hotspots_oracle": len(ho), "true_positive": tp,
                     "precision": tp / len(hd) if hd else float("nan"),
                     "recall": tp / len(ho) if ho else float("nan"),
                     "spearman_rho": float(rho),
                     "normal_videos_as_hotspots": sum(1 for v in hd if O[v][1] == "Normal")}
    return out


def audit_table(audit):
    by = defaultdict(list)
    for a in audit:
        if a["clips"]:
            by[a["true_class"]].append(a)
    rows = []
    for cls in sorted(by, key=lambda c: (c == "Normal", c)):
        A = by[cls]
        rows.append({"class": cls, "videos": len(A),
                     "any_crime_clip": sum(a["crime_clips"] > 0 for a in A),
                     "mean_crime_share": float(np.mean([a["crime_clip_share"] for a in A])),
                     "majority_correct": (sum(a["majority_crime_class"] == cls for a in A)
                                          if cls != "Normal" else None)})
    crime = [a for a in audit if a["clips"] and a["true_class"] != "Normal"]
    normal = [a for a in audit if a["clips"] and a["true_class"] == "Normal"]
    tot = {"crime_videos": len(crime), "crime_videos_missed": sum(a["crime_clips"] == 0 for a in crime),
           "crime_majority_correct": sum(a["majority_crime_class"] == a["true_class"] for a in crime),
           "normal_videos": len(normal), "normal_videos_flagged": sum(a["crime_clips"] > 0 for a in normal),
           "normal_mean_share": float(np.mean([a["crime_clip_share"] for a in normal])),
           "crime_mean_share": float(np.mean([a["crime_clip_share"] for a in crime]))}
    return rows, tot


def figures(s, cam, audit_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "serif"})
    near = s["near"]

    # Fig 1: decision outcomes vs the oracle, near-camera trips.
    col = {"correct_none": "#c9d1d9", "same_detour": "#8b949e", "false_detour": "#e8a33d",
           "missed_detour": "#d1495b", "wrong_detour": "#7a5195"}
    lab = {"correct_none": "Both stay on shortest", "same_detour": "Same detour as oracle",
           "false_detour": "False detour", "missed_detour": "Missed detour",
           "wrong_detour": "Different detour"}
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    y = np.arange(len(ORDER))
    left = np.zeros(len(ORDER))
    for o in OUTCOMES:
        v = np.array([near[c][o][0] for c in ORDER]) * 100
        ax.barh(y, v, left=left, color=col[o], label=lab[o], height=0.68, edgecolor="white", lw=0.4)
        left += v
    ax.set_yticks(y, [PLAIN[c] for c in ORDER]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("Share of near-camera trips (%)")
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.3), frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "e1_decision_outcomes.pdf"); fig.savefig(FIG / "e1_decision_outcomes.png", dpi=200)
    plt.close(fig)

    # Fig 2: true risk removed vs what the system claims, on trips it detours.
    conds = [c for c in ORDER if c != "BLIND"]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    yy = np.arange(len(conds))
    for i, c in enumerate(conds):
        for k, mk, colr, off in (("claimed_on_detours", "o", "#8b949e", -0.12),
                                 ("realised_on_detours", "s", "#1f6feb", 0.12)):
            m, lo, hi = near[c][k]
            ax.errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt=mk, color=colr, ms=3.5,
                        capsize=1.5, lw=0.8, label=None)
    ax.plot([], [], "o", color="#8b949e", ms=3.5, label="Claimed by the system")
    ax.plot([], [], "s", color="#1f6feb", ms=3.5, label="Realised (oracle map)")
    ax.axvline(0, color="#555", lw=0.6)
    ax.set_yticks(yy, [PLAIN[c] for c in conds]); ax.invert_yaxis()
    ax.set_xlabel("Exposure reduction on detoured trips (%)")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "e1_claimed_vs_realised.pdf"); fig.savefig(FIG / "e1_claimed_vs_realised.png", dpi=200)
    plt.close(fig)

    # Fig 3: video-level detector audit by true class.
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    xs = np.arange(len(audit_rows))
    ax.bar(xs, [100 * r["mean_crime_share"] for r in audit_rows],
           color=["#d1495b" if r["class"] == "Normal" else "#8b949e" for r in audit_rows])
    for x, r in zip(xs, audit_rows):
        ax.text(x, 100 * r["mean_crime_share"] + 1.5, f"n={r['videos']}", ha="center", fontsize=6)
    ax.set_xticks(xs, [r["class"] for r in audit_rows], rotation=35, ha="right")
    ax.set_ylabel("Crime clips (%)")
    fig.tight_layout(); fig.savefig(FIG / "e1_video_audit.pdf"); fig.savefig(FIG / "e1_video_audit.png", dpi=200)
    plt.close(fig)


def fmt(t, pct=True, d=1):
    m, lo, hi = t
    k = 100 if pct else 1
    return f"{k * m:.{d}f} [{k * lo:.{d}f}, {k * hi:.{d}f}]"


def tables(s, cam, audit_rows, tot, meta):
    TAB.mkdir(parents=True, exist_ok=True)
    near, rnd = s["near"], s["random"]
    L = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "Condition & Agree & False det. & Missed det. & Captured \\\\", "\\midrule"]
    for c in ORDER:
        x = near[c]
        L.append(f"{LABEL[c]} & {100 * x['agree'][0]:.1f} & {100 * x['false_detour'][0]:.1f} & "
                 f"{100 * x['missed_detour'][0]:.1f} & {100 * x['captured'][0]:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "e1_outcomes.tex").write_text("\n".join(L) + "\n")

    L = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "$\\tau$ & Hotspots & Precision & Recall & $\\rho$ \\\\", "\\midrule"]
    for c in ["D@0.6", "D@0.7", "D@0.8", "D@0.9"]:
        x = cam[c]
        L.append(f"{c[2:]} & {x['hotspots_detector']} & {x['precision']:.2f} & {x['recall']:.2f} & "
                 f"{x['spearman_rho']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "e1_hotspots.tex").write_text("\n".join(L) + "\n")

    L = ["\\begin{tabular}{lrrr}", "\\toprule",
         "True class & Videos & $\\geq$1 crime clip & Majority correct \\\\", "\\midrule"]
    for r in audit_rows:
        mc = "--" if r["majority_correct"] is None else str(r["majority_correct"])
        L.append(f"{r['class']} & {r['videos']} & {r['any_crime_clip']} & {mc} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "e1_audit.tex").write_text("\n".join(L) + "\n")

    d6, b, sh = near["D@0.6"], near["BLIND"], near["SHUF"]
    best_tau = max(["D@0.6", "D@0.7", "D@0.8", "D@0.9"], key=lambda c: near[c]["captured"][0])
    mac = {
        "ELayouts": meta["layouts"], "EVideos": meta["known_videos"], "EWithheld": meta["excluded_withheld"],
        "ENearPairs": d6["n_pairs"], "ERandPairs": rnd["D@0.6"]["n_pairs"],
        "ECrimeVideos": tot["crime_videos"], "ECrimeMissed": tot["crime_videos_missed"],
        "ECrimeMajority": tot["crime_majority_correct"], "ENormalVideos": tot["normal_videos"],
        "ENormalFlagged": tot["normal_videos_flagged"],
        "ENormalShare": f"{100 * tot['normal_mean_share']:.1f}", "ECrimeShare": f"{100 * tot['crime_mean_share']:.1f}",
        "EAgree": f"{100 * d6['agree'][0]:.1f}", "EAgreeCI": f"{100 * d6['agree'][1]:.1f}--{100 * d6['agree'][2]:.1f}",
        "EFalseDet": f"{100 * d6['false_detour'][0]:.1f}", "EMissedDet": f"{100 * d6['missed_detour'][0]:.1f}",
        "EWrongDet": f"{100 * d6['wrong_detour'][0]:.1f}",
        "ECaptured": f"{100 * d6['captured'][0]:.1f}",
        "ECapturedCI": f"{100 * d6['captured'][1]:.1f}--{100 * d6['captured'][2]:.1f}",
        "ECapturedShuf": f"{100 * sh['captured'][0]:.1f}", "ECapturedBlind": f"{100 * b['captured'][0]:.1f}",
        "EOracleRed": f"{d6['oracle_pct'][0]:.1f}", "ERealRed": f"{d6['realised_pct'][0]:.1f}",
        "EClaimed": f"{d6['claimed_on_detours'][0]:.1f}", "ERealised": f"{d6['realised_on_detours'][0]:.1f}",
        "EFalseClaim": f"{100 * d6['false_claim_rate'][0]:.1f}",
        "EExtraM": f"{d6['extra_m_on_detours'][0]:.0f}",
        "ERandAgree": f"{100 * rnd['D@0.6']['agree'][0]:.1f}",
        "ERandCaptured": f"{100 * rnd['D@0.6']['captured'][0]:.1f}",
        "EBestTau": best_tau[2:], "EBestTauCaptured": f"{100 * near[best_tau]['captured'][0]:.1f}",
        "EHotPrec": f"{cam['D@0.6']['precision']:.2f}", "EHotRec": f"{cam['D@0.6']['recall']:.2f}",
        "ERho": f"{cam['D@0.6']['spearman_rho']:.2f}",
        "ENormalHot": cam["D@0.6"]["normal_videos_as_hotspots"],
    }
    (TAB / "e1_macros.tex").write_text(
        "% Generated by experiments/e1_error_propagation/analyze.py -- do not edit by hand.\n"
        + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
    return mac


def main() -> int:
    if not (RES / "per_pair.csv").exists():
        sys.exit("Run experiments/e1_error_propagation/run.py first.")
    rows, cams, audit, meta = load()
    s = summarise(per_layout_metrics(rows))
    cam = camera_metrics(cams)
    audit_rows, tot = audit_table(audit)
    figures(s, cam, audit_rows)
    mac = tables(s, cam, audit_rows, tot, meta)
    (RES / "summary.json").write_text(json.dumps({"meta": meta, "conditions": s, "camera_level": cam,
                                                  "video_audit": {"by_class": audit_rows, "totals": tot},
                                                  "macros": mac}, indent=1, default=float))
    md = ["# E1 summary (generated)", "",
          f"{meta['layouts']} layouts; {s['near']['D@0.6']['n_pairs']} near-camera and "
          f"{s['random']['D@0.6']['n_pairs']} random trips; mean [95% CI over layouts].", "",
          "| Condition | Agree with oracle (%) | False detour (%) | Missed detour (%) | Benefit captured (%) |",
          "| --- | --- | --- | --- | --- |"]
    for c in ORDER:
        x = s["near"][c]
        md.append(f"| {PLAIN[c]} | {fmt(x['agree'])} | {fmt(x['false_detour'])} | "
                  f"{fmt(x['missed_detour'])} | {fmt(x['captured'])} |")
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(json.dumps(mac, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
