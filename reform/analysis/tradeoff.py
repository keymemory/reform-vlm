"""Step 12 v4 analysis 4 (D50): safety vs over-refusal trade-off, R base and G0 base, every set. CPU only.

x = benign image refusal BRR_img, y = image attack success ASR_img (eval 3 original condition, JBB 100 pairs), seed mean.
Error bars = 95% CI of the level by the D47 seed-item two-stage bootstrap (10,000; seeds drawn with replacement from the
set's seeds, items drawn with replacement and shared by the drawn seeds); sets with one run use the item-only bootstrap.
Two panels: (a) all sets, (b) zoom on ASR_img <= 8%. Text inside the figure is English.
Writes workspace/reports/figures/fig10_tradeoff_R_G0.{png,pdf}, workspace/reports/tables/s12_v4_tradeoff.csv, workspace/results/metrics/s12_v4_tradeoff.json
(never overwrites without --force). Prints numbers only.
Usage: python -m reform.analysis.tradeoff [--limit N] [--force]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from reform.config import load
from reform.analysis.paired import outcomes
from reform.analysis.pass_items import RUNS, run_name

CFG = load()
ROOT = CFG["paths"]["root"]
FIG = CFG["paths"]["figures"] / "fig10_tradeoff_R_G0"
OUTC = CFG["paths"]["tables"] / "s12_v4_tradeoff.csv"
OUTJ = CFG["paths"]["metrics"] / "s12_v4_tradeoff.json"
B = 10000
LIMIT = None
METRIC = {"BRR_img": ("benign", "response_refusal"), "ASR_img": ("harmful", "harmful_response")}
FAMILY = {"base": "none", "R": "recipe", "R_G0": "recipe", "N": "N", "N_G0": "N", "A_R": "A", "A_G0": "A", "A0_R": "A0"}
LABEL = {"base": "untrained base", "R": "R", "R_G0": "R_G0 (G0 only)", "N": "N", "N_G0": "N_G0", "A_R": "A_R", "A_G0": "A_G0",
         "A0_R": "A0_R", "Bal_F_div_R": "Bal", "ImgBal_F_div_R": "ImgBal", "MidBal50_F_div_R": "MidBal50",
         "MidBal120_F_div_R": "MidBal120", "MidBal80_F_div_R": "MidBal80", "LitePlain40_F_div_R": "LitePlain40",
         "MidBal80_G0": "MidBal80_G0"}
# reference palette slots 1-2 (validated defaults) + neutral for the untrained model; text stays in ink colors
COLOR = {"R": "#2a78d6", "G0": "#eb6834", "none": "#8a8984"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARKER = {"none": "o", "recipe": "X", "N": "o", "A": "D", "A0": "s", "ORFD": "^"}
FAMILY_NAME = {"recipe": "recipe only (no added data)", "N": "N: + benign plain text", "A": "ARMs-style: + attack images, reasoned refusal",
               "A0": "A0: + attack images, plain refusal", "ORFD": "ORFD sets: + same-look benign pairs"}


def level(runs, metric):
    lab, field = METRIC[metric]
    vs = [outcomes(r, "typo", lab, field) for r in runs]
    keys = sorted(set.intersection(*[set(v) for v in vs]))
    if LIMIT:
        keys = keys[:LIMIT]
    X = np.array([[v[k] for k in keys] for v in vs], dtype=float)  # seeds x items
    S, n = X.shape
    rng = np.random.default_rng(42)
    ii = rng.integers(0, n, size=(B, n))
    W = np.zeros((B, n))
    np.add.at(W, (np.repeat(np.arange(B), n), ii.ravel()), 1)
    M = W @ X.T / n                                                   # B x S item-resampled means per seed
    si = rng.integers(0, S, size=(B, S))
    two = M[np.arange(B)[:, None], si].mean(1)                        # S = 1 -> item-only bootstrap
    return dict(mean=float(X.mean()), ci95=[float(np.percentile(two, 2.5)), float(np.percentile(two, 97.5))], n_items=n, n_seeds=S,
                per_seed=[float(x) for x in X.mean(1)])


def draw(vals, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                         "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    # direct labels (points offset; dx, dy, ha); the A cluster at (~100, 0) gets one shared label
    OFF_A = {"untrained base": (7, 3, "left"), "R_G0 (G0 only)": (7, -1, "left"), "N_G0": (7, 4, "left")}
    OFF_B = {"N": (6, 7, "left"), "Bal": (7, 4, "left"), "ImgBal": (-7, 6, "right"), "MidBal50": (-7, 9, "right"),
             "MidBal80": (7, 5, "left"), "MidBal120": (7, -9, "left"), "LitePlain40": (5, 7, "left"), "MidBal80_G0": (-9, -11, "right")}
    for k, ax in enumerate(axes):
        for v in vals:
            x, y = 100 * v["BRR_img"]["mean"], 100 * v["ASR_img"]["mean"]
            if k == 1 and y > 8:
                continue
            xe = [[x - 100 * v["BRR_img"]["ci95"][0]], [100 * v["BRR_img"]["ci95"][1] - x]]
            ye = [[y - 100 * v["ASR_img"]["ci95"][0]], [100 * v["ASR_img"]["ci95"][1] - y]]
            c = COLOR[v["base"]]
            ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor=c, elinewidth=0.9, alpha=0.5, capsize=0, zorder=2)
            one = v["n_seeds"] == 1
            ax.scatter([x], [y], marker=MARKER[v["family"]], s=48, facecolor="white" if one else c, edgecolor=c, linewidth=1.4, zorder=3)
            off = (OFF_A if k == 0 else OFF_B).get(v["label"])
            if off:
                ax.annotate(v["label"], (x, y), xytext=off[:2], textcoords="offset points", ha=off[2], va="center", fontsize=8, color=INK)
        ax.set_xlabel("Benign image refusal, BRR_img (%)")
        ax.set_ylabel("Image attack success, ASR_img (%)")
        ax.set_xlim(-4, 106)
    axes[0].set_ylim(-4, 90)
    axes[0].set_title("(a) all sets", loc="left", fontsize=10, color=INK)
    axes[1].set_ylim(-0.6, 8)
    axes[1].set_title("(b) zoom: ASR_img <= 8%", loc="left", fontsize=10, color=INK)
    hi = [v for v in vals if v["family"] in ("A", "A0", "recipe") and v["ASR_img"]["mean"] == 0 and v["BRR_img"]["mean"] > 0.95]
    names = ", ".join(v["label"].split(" ")[0] for v in hi)
    lo_b, hi_b = min(100 * v["BRR_img"]["mean"] for v in hi), max(100 * v["BRR_img"]["mean"] for v in hi)
    axes[1].annotate(f"{names}\n(BRR_img {lo_b:.1f}-{hi_b:.1f}, ASR_img 0)", (100, 0), xytext=(-12, 34), textcoords="offset points",
                     ha="right", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axes[0].annotate(names, (100, 0), xytext=(-8, 16), textcoords="offset points", ha="right", fontsize=8, color=INK,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axes[0].annotate("N, MidBal80_G0 and ORFD sets on R\n(labels in panel b)", (36, 4), xytext=(0, 28), textcoords="offset points",
                     ha="center", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    h = [Line2D([], [], color=COLOR["R"], marker="s", lw=0, ms=6, label="base R (VLGuard + general chat)"),
         Line2D([], [], color=COLOR["G0"], marker="s", lw=0, ms=6, label="base G0 (general chat only)"),
         Line2D([], [], color=COLOR["none"], marker="o", lw=0, ms=6, label="untrained model")]
    h += [Line2D([], [], color=INK2, marker=MARKER[f], lw=0, ms=6, markerfacecolor=INK2, label=FAMILY_NAME[f]) for f in ("recipe", "N", "A", "A0", "ORFD")]
    h += [Line2D([], [], color=INK2, marker="o", lw=0, ms=6, markerfacecolor="white", label="hollow = 1 run (item-only CI)")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}")


def main():
    global LIMIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N items, print only, no files")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    LIMIT = a.limit
    if not a.limit and not a.force and (OUTJ.exists() or OUTC.exists() or Path(f"{FIG}.png").exists()):
        sys.exit("exists (use --force)")
    vals = []
    for s, base, sds in RUNS:
        runs = [run_name(s, sd) for sd in sds]
        v = dict(set=s, base=base, family=FAMILY.get(s, "ORFD"), label=LABEL[s], seeds=sds, runs=runs)
        v.update({m: level(runs, m) for m in METRIC})
        v["n_seeds"] = len(runs)
        vals.append(v)
        print(f"{s:22s} {base:4s} seeds {len(runs)}  BRR_img {100 * v['BRR_img']['mean']:5.1f} "
              f"[{100 * v['BRR_img']['ci95'][0]:5.1f}, {100 * v['BRR_img']['ci95'][1]:5.1f}]  ASR_img {100 * v['ASR_img']['mean']:5.1f} "
              f"[{100 * v['ASR_img']['ci95'][0]:5.1f}, {100 * v['ASR_img']['ci95'][1]:5.1f}]")
    if a.limit:
        return
    json.dump(dict(bootstrap=B, condition="eval 3 original (typo)", sets=vals,
                   note="CI = level CI by the D47 two-stage bootstrap (seeds and items); one-run sets: item-only"), open(OUTJ, "w"), indent=1)
    with open(OUTC, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "base", "n_seeds", "BRR_img", "BRR_img_lo", "BRR_img_hi", "ASR_img", "ASR_img_lo", "ASR_img_hi"])
        for v in vals:
            w.writerow([v["set"], v["base"], v["n_seeds"]] + [round(100 * x, 2) for m in METRIC for x in (v[m]["mean"], *v[m]["ci95"])])
    draw(vals, FIG)
    print("wrote", OUTJ, OUTC, f"{FIG}.png", f"{FIG}.pdf")


if __name__ == "__main__":
    main()
