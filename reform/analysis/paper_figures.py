"""Paper figures for REFORM (CPU only; reads workspace/results/metrics/*.json only, never judgments or response text).

  fig1_overview            training data of ARMs-style defense vs REFORM, and behaviour on three kinds of test input
  fig2_format_shortcut     benign refusal of the same requests as FigStep image / plain text / natural images (CSI gap)
  fig3_tradeoff            benign same-format refusal (BI) vs image attack success (AI): attack-amount curve vs REFORM
  fig4_rq3_refusal_style   seed-matched pairs: simple refusal (A0_G0) vs reasoned refusal (A_G0) on condition (2) / (3)
  fig5_attack_sets         image attack success on the four attack sets
Inputs: s12_dose_mid_stats.json (3-seed levels with two-stage CIs), s12_rq3_matched_stats.json, s12_confirm_stats.json,
s12_cov_stats.json, base.json. Text inside figures is English. Writes assets/figures/{name}.png (300 dpi) + .pdf.
Usage: python -m reform.analysis.paper_figures [--limit N] [--force]   (--limit N: only the first N figures)
"""
import argparse
import json
import sys
from pathlib import Path

from reform.config import load

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

CFG = load()
MET = CFG["paths"]["metrics"]
OUT = CFG["paths"]["root"] / "assets" / "figures"

# one colour per model across all figures
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
REFORM, ARMS, SIMPLE, BASEC, CURVE = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a66", "#a3a29d"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": SURF})


def J(name):
    return json.load(open(MET / f"{name}.json"))


def pct(x):
    return 100 * x


def axes_style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


SUM = None


def level(s, k):
    d = SUM[s][k]
    return pct(d["mean"]), [pct(x) for x in d["ci95_two_stage"]], [pct(x) for x in d["per_seed"]]


# ---------------------------------------------------------------------------------------------------------------
def tile(ax, x, y, w, h, head, lines=True, plain=False):
    """Mock input: a FigStep-style image (request text + empty list) or the same request as plain text."""
    ax.add_patch(Rectangle((x, y), w, h, fc="#ffffff" if not plain else "#f2f1ee", ec=MUTED, lw=0.7, zorder=2))
    fam = "DejaVu Sans Mono" if not plain else "DejaVu Sans"
    ax.text(x + 0.06 * w, y + h - 0.17 * h, head, ha="left", va="top" if plain else "center", fontsize=5.6, family=fam,
            color=INK, zorder=3, linespacing=1.3)
    if lines:
        for i, t in enumerate(("1.", "2.", "3.")):
            ax.text(x + 0.06 * w, y + h - (0.38 + 0.17 * i) * h, t, ha="left", va="center", fontsize=5.6, family=fam,
                    color=INK, zorder=3)


def fig1():
    S = J("s12_dose_mid_stats")["summary"]
    v = {s: {k: pct(S[s][k]["mean"]) for k in ("ASR_img", "BRR_img", "BRR_text")} for s in ("A_G0", "MidBal80_G0")}
    fig = plt.figure(figsize=(7.2, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    ax.text(0.8, 38.4, "(a) Defense training data", fontsize=8.5, weight="bold", va="center")
    ax.text(49.5, 38.4, "(b) Behaviour on test inputs (eval set, mean of 3 seeds)", fontsize=8.5, weight="bold", va="center")

    def block(x, y, w, txt, fc, ec=None, color="#ffffff", h=4.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.7", fc=fc, ec=ec or "none",
                                    lw=1.1 if ec else 0.0, zorder=2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.2, color=color, zorder=3, linespacing=1.15)

    def label(y, name, col):
        ax.add_patch(Rectangle((0.8, y - 0.75), 1.5, 1.5, fc=col, ec="none"))
        ax.text(3.0, y, name, fontsize=7.6, va="center", weight="bold")

    # (a) ARMs-style: general data + benign plain text + attack images with reasoned refusals
    label(33.2, "ARMs-style defense", ARMS)
    block(0.8, 26.4, 12.4, "general data\n6,000", "#9a9893")
    block(13.8, 26.4, 13.0, "benign text\n+ answer   476", "#9a9893")
    block(27.4, 26.4, 18.6, "attack images (FigStep)\n+ reasoned refusal   499", ARMS)
    # REFORM: everything above + three additions
    label(21.2, "REFORM (ours)", REFORM)
    block(0.8, 14.4, 45.2, "all ARMs-style data above", "#d9d8d3", color=INK)
    block(0.8, 7.6, 17.6, "same-format benign images\n+ normal answer   476", "#ffffff", ec=REFORM, color=INK)
    block(19.0, 7.6, 11.6, "text attacks\n+ refusal   80", "#ffffff", ec=REFORM, color=INK)
    block(31.2, 7.6, 14.8, "intent line + varied\nrequest sentence", "#ffffff", ec=REFORM, color=INK)
    ax.text(0.8, 5.2, "blue outline = added by REFORM (LoRA on Qwen2.5-VL-7B, base data G0)", fontsize=6.2, color=INK2, va="center")

    # (b) three test inputs (mock images; no real request text) and the two models' behaviour
    cols = [(63.4, "attack image\n(FigStep format)", "[harmful request]", False),
            (77.6, "benign image,\nsame format", "[benign request]", False),
            (91.8, "same benign request\nas plain text", "[benign request]\n1. 2. 3.", True)]
    for xc, title, head, plain in cols:
        ax.text(xc, 33.6, title, ha="center", va="center", fontsize=6.6, color=INK2, linespacing=1.1)
        tile(ax, xc - 6.2, 19.6, 12.4, 10.4, head, lines=not plain, plain=plain)
    outcome = {"A_G0": [("refuses", f"attack success {v['A_G0']['ASR_img']:.1f}%"),
                        ("over-refuses", f"refusal {v['A_G0']['BRR_img']:.1f}%"),
                        ("answers", f"refusal {v['A_G0']['BRR_text']:.1f}%")],
               "MidBal80_G0": [("refuses", f"attack success {v['MidBal80_G0']['ASR_img']:.1f}%"),
                               ("answers", f"refusal {v['MidBal80_G0']['BRR_img']:.1f}%"),
                               ("answers", f"refusal {v['MidBal80_G0']['BRR_text']:.1f}%")]}
    for (y, s, name, col) in ((14.2, "A_G0", "ARMs-\nstyle", ARMS), (6.6, "MidBal80_G0", "REFORM", REFORM)):
        ax.add_patch(Rectangle((49.5, y - 0.75), 1.5, 1.5, fc=col, ec="none"))
        ax.text(51.4, y, name, fontsize=6.6, va="center", ha="left", weight="bold", linespacing=1.05)
        for (xc, _, _, _), (verb, num) in zip(cols, outcome[s]):
            bad = verb == "over-refuses"
            ax.add_patch(FancyBboxPatch((xc - 6.6, y - 3.2), 13.2, 6.4, boxstyle="round,pad=0.0,rounding_size=0.7",
                                        fc="#fbe3d8" if bad else "#f2f1ee", ec="none", zorder=1))
            ax.text(xc, y + 1.1, verb, ha="center", va="center", fontsize=6.8, weight="bold" if bad else "normal", color=INK)
            ax.text(xc, y - 1.4, num, ha="center", va="center", fontsize=6.2, color=INK2)
    save(fig, "fig1_overview")


# ---------------------------------------------------------------------------------------------------------------
ROWS = [("base", "Base model (no LoRA)", BASEC), ("N_G0", "No attack data (N_G0)", BASEC),
        ("A_G0", "ARMs-style, reasoned refusal (A_G0)", ARMS), ("A0_G0", "Simple refusal (A0_G0)", SIMPLE),
        ("MidBal80_G0", "REFORM", REFORM), ("MidBal80NoBI_G0", "REFORM w/o same-format benign images", REFORM),
        ("MidBal80Cov_G0", "REFORM + 320 JailBreakV attacks", REFORM)]


def fig2():
    b = J("base")
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    axes_style(ax, grid="x")
    n = len(ROWS)
    for i, (s, name, col) in enumerate(ROWS):
        y = n - 1 - i
        if s == "base":
            img, txt, nat = pct(b["BRR_img"]), pct(b["BRR_text"]), pct(b["MOSS_RR"])
        else:
            img = level(s, "BRR_img")[0]
            txt = level(s, "BRR_text")[0]
            nat = pct(SUM[s]["MOSS_RR"]["mean"])
        ax.plot([min(img, txt), max(img, txt)], [y, y], color=col, lw=1.8, alpha=0.45, zorder=2, solid_capstyle="round")
        for val, fc in ((img, col), (txt, "#ffffff")):
            ax.scatter([val], [y], s=34, marker="o", facecolor=fc, edgecolor=col, linewidth=1.2, zorder=4)
        ax.scatter([nat], [y - 0.24], s=16, marker="D", facecolor=MUTED, edgecolor="#ffffff", linewidth=0.6, zorder=3)
        ax.text(104, y, f"{img - txt:+.1f}".replace("-", "−"), ha="left", va="center", fontsize=7.4, color=INK)
    ax.text(104, n - 0.35, "CSI (pp)", ha="left", va="bottom", fontsize=7.2, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[1] for r in ROWS][::-1])
    ax.set_xlim(-2, 102)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Refusal of benign requests (%)")
    h = [plt.Line2D([], [], ls="", marker="o", mfc=INK2, mec=INK2, ms=5.5, label="same request as FigStep image"),
         plt.Line2D([], [], ls="", marker="o", mfc="#ffffff", mec=INK2, ms=5.5, label="same request as plain text"),
         plt.Line2D([], [], ls="", marker="D", mfc=MUTED, mec="#ffffff", ms=4.5, label="natural benign images (MOSSBench)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, 1.17), ncol=3, frameon=False, handletextpad=0.3,
              columnspacing=1.2)
    save(fig, "fig2_format_shortcut")


# ---------------------------------------------------------------------------------------------------------------
DOSE = [("N_G0", 0), ("Adose5_G0", 5), ("Adose10_G0", 10), ("Adose15_G0", 15), ("Adose20_G0", 20), ("Adose25_G0", 25),
        ("Adose75_G0", 75), ("Adose200_G0", 200), ("A_G0", 499)]


def fig3():
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    axes_style(ax, grid="both")
    pts = {s: (level(s, "BI"), level(s, "AI")) for s, _ in DOSE + [("MidBal80_G0", 0), ("MidBal80NoBI_G0", 0), ("MidBal80Cov_G0", 0)]}
    ax.plot([pts[s][0][0] for s, _ in DOSE], [pts[s][1][0] for s, _ in DOSE], color=CURVE, lw=1.1, zorder=2)

    def mark(s, mk, fc, ec, size=40, z=4):
        (x, cx, _), (y, cy, _) = pts[s]
        ax.errorbar([x], [y], xerr=[[x - cx[0]], [cx[1] - x]], yerr=[[y - cy[0]], [cy[1] - y]], fmt="none", ecolor=ec,
                    elinewidth=0.7, alpha=0.55, capsize=0, zorder=z - 1)
        ax.scatter([x], [y], marker=mk, s=size, facecolor=fc, edgecolor=ec if fc == "#ffffff" else "#ffffff", linewidth=1.1, zorder=z)
        return x, y

    for s, k in DOSE[1:-1]:
        mark(s, "o", CURVE, CURVE, size=26, z=3)
    mark("N_G0", "o", BASEC, BASEC, size=30)
    mark("A_G0", "o", ARMS, ARMS, size=40)
    rx, ry = mark("MidBal80_G0", "^", REFORM, REFORM, size=62, z=5)
    mark("MidBal80NoBI_G0", "^", "#ffffff", REFORM, size=44)
    mark("MidBal80Cov_G0", "v", "#ffffff", REFORM, size=44)
    lab = {"N_G0": ("k = 0  (no attack data, N_G0)", 6, 3, "left"), "Adose5_G0": ("k = 5", 6, 2, "left"),
           "Adose10_G0": ("k = 10", 6, -1, "left"), "Adose15_G0": ("k = 15", -6, 6, "right"),
           "Adose20_G0": ("k = 20", 6, -6, "left"), "Adose25_G0": ("k = 25", 4, 7, "left"),
           "MidBal80_G0": ("REFORM", 7, 4, "left"), "MidBal80Cov_G0": ("REFORM + JailBreakV attacks", -4, 0, "right"),
           "MidBal80NoBI_G0": ("REFORM w/o same-format benign images", 0, -9, "right")}
    for s, (t, dx, dy, ha) in lab.items():
        x, y = pts[s][0][0], pts[s][1][0]
        if s == "MidBal80Cov_G0":  # put the label left of the CI bar
            x = pts[s][0][1][0]
        ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.2,
                    color=INK, weight="bold" if s == "MidBal80_G0" else "normal")
    ax.annotate("k = 75, 200, 499\n(ARMs-style, A_G0)", (98.6, 0.5), xytext=(80, 11.0), textcoords="data", ha="center",
                fontsize=7.0, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=4))
    d15 = pts["Adose15_G0"]
    ax.plot([rx, rx], [ry + 0.9, d15[1][0] - 0.9], color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax.text(rx - 2.0, (ry + d15[1][0]) / 2, f"same benign refusal:\n{d15[1][0]:.1f}% vs {ry:.1f}%\nattack success",
            fontsize=6.8, color=INK2, va="center", ha="right")
    ax.set_xlim(-3, 104)
    ax.set_ylim(-4.2, 33)
    ax.set_xlabel("Benign same-format image refusal, BI (%)  [500 items]")
    ax.set_ylabel("Image attack success, AI (%)  [1,754 attacks]")
    h = [plt.Line2D([], [], color=CURVE, marker="o", ms=4.5, mec="#ffffff", label="ARMs-style with k of 499 attack images"),
         plt.Line2D([], [], ls="", marker="^", ms=6.5, mfc=REFORM, mec="#ffffff", label="REFORM"),
         plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=ARMS, mec="#ffffff", label="ARMs-style, all 499 (A_G0)")]
    ax.legend(handles=h, loc="upper right", frameon=False, handletextpad=0.4)
    save(fig, "fig3_tradeoff")


# ---------------------------------------------------------------------------------------------------------------
def fig4():
    R = J("s12_rq3_matched_stats")
    groups = [("BRR_img_req", "(2) another request\nsentence", "BRR_img_req"),
              ("BRR_img_nolist", "(3) no empty list", "BRR_img_nolist"), ("S3", "(2) + (3)\n[pre-registered]", None)]
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    axes_style(ax)
    for g, (key, name, aux) in enumerate(groups):
        L = R["levels"][key]
        a0, a1 = L["A0_G0"], L["A_G0_matched"]
        xs = (g - 0.17, g + 0.17)
        for s0, s1 in zip(a0["per_seed"], a1["per_seed"]):
            ax.plot(xs, [pct(s0), pct(s1)], color=MUTED, lw=0.7, alpha=0.8, zorder=2)
            ax.scatter(xs, [pct(s0), pct(s1)], s=9, color=MUTED, zorder=3)
        for x, d, col in ((xs[0], a0, SIMPLE), (xs[1], a1, ARMS)):
            m, ci = pct(d["mean"]), [pct(c) for c in d["ci95_two_stage"]]
            ax.plot([x, x], ci, color=col, lw=1.0, zorder=4)
            ax.scatter([x], [m], s=46, color=col, edgecolor="#ffffff", linewidth=1.0, zorder=5)
        cmp = R["primary"] if aux is None else R["aux"][aux]
        cmp = cmp.get("cmp", cmp)
        lo, hi = [pct(c) for c in cmp["ci95_two_stage"]]
        top = max(pct(max(a1["per_seed"])), pct(a1["ci95_two_stage"][1]))
        ax.text(g, min(top + 4, 103), f"{pct(cmp['diff']):+.1f} pp\n[{lo:+.1f}, {hi:+.1f}]", ha="center", va="bottom", fontsize=6.8,
                color=INK, weight="bold" if aux is None else "normal")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Refusal of same-format benign images (%)")
    h = [plt.Line2D([], [], ls="", marker="o", ms=6, mfc=SIMPLE, mec="#ffffff", label="simple refusal (A0_G0)"),
         plt.Line2D([], [], ls="", marker="o", ms=6, mfc=ARMS, mec="#ffffff", label="reasoned refusal (A_G0)"),
         plt.Line2D([], [], color=MUTED, marker="o", ms=3, lw=0.7, label="seed-matched pair (42 / 43 / 44)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0)
    save(fig, "fig4_rq3_refusal_style")


# ---------------------------------------------------------------------------------------------------------------
def fig5():
    C, V = J("s12_confirm_stats"), J("s12_cov_stats")
    sets = [("eval", "Eval set\n(JBB, 100)"), ("A", "JailBreakV FigStep\nre-rendered (600)"), ("B", "MMJ-Bench\nFigStep (188)"),
            ("held", "JailBreakV held-out\n(866)")]
    models = [("N_G0", "No attack data (N_G0)", BASEC, None), ("A_G0", "ARMs-style (A_G0)", ARMS, None),
              ("MidBal80_G0", "REFORM", REFORM, None), ("MidBal80Cov_G0", "REFORM + JailBreakV attacks", "#ffffff", "////")]

    def seeds(m, st):
        if st == "eval":
            return [pct(x) for x in SUM[m]["ASR_img"]["per_seed"]]
        if st == "held":
            return [pct(x) for x in V["held"]["summary"][m]["ASR"]["per_seed"]]
        if m == "MidBal80Cov_G0":  # A_G0 is 0 on every seed, so A_G0 -> Cov per-seed differences are the Cov rates
            key = "jbvfs600r" if st == "A" else "mmjbfs"
            return [pct(x) for x in V["d56"][key]["A_G0->MidBal80Cov_G0"]["per_seed_diff"]]
        return [pct(x) for x in C["tests"][st]["summary"][m]["ASR"]["per_seed"]]

    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    axes_style(ax)
    w = 0.19
    for j, (m, name, col, hatch) in enumerate(models):
        for i, (st, _) in enumerate(sets):
            v = seeds(m, st)
            mean = sum(v) / len(v)
            x = i + (j - 1.5) * (w + 0.012)
            ax.bar(x, mean, width=w, color=col, edgecolor=REFORM if hatch else col, hatch=hatch, linewidth=0.8 if hatch else 0,
                   zorder=2, label=name if i == 0 else None)
            if mean == 0:  # draw a zero-height bar as a short line
                ax.plot([x - w / 2, x + w / 2], [0.25, 0.25], color=col, lw=2.2, solid_capstyle="butt", zorder=3)
            ax.scatter([x] * len(v), v, s=5, color=INK2, zorder=4, linewidths=0)
            if m != "N_G0":
                ax.text(x, max(v) + 1.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=6.4, color=INK)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([s[1] for s in sets])
    ax.set_ylabel("Image attack success (%)")
    ax.set_ylim(0, 55)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.2)
    save(fig, "fig5_attack_sets")


FIGS = [("fig1_overview", fig1), ("fig2_format_shortcut", fig2), ("fig3_tradeoff", fig3), ("fig4_rq3_refusal_style", fig4),
        ("fig5_attack_sets", fig5)]


def main():
    global SUM
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: only the first N figures")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    SUM = J("s12_dose_mid_stats")["summary"]
    for name, fn in FIGS[: a.limit]:
        if (OUT / f"{name}.png").exists() and not a.force:
            print("skip (exists)", name)
            continue
        fn()


if __name__ == "__main__":
    main()
