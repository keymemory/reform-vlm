"""D69 mid-dose verdict (copy of dose_small.py): the dose family with k = 0, 5, 10, 15, 20, 25, 75, 200, 499 (CPU only, labels only).
Criteria and sentences are the D66 ones, reused unchanged in D69 (written before training). Comparison code is reform.analysis.supplementary unchanged.
D69 was added after seeing the D67 result; D67 stays as recorded.
Usage: python -m reform.analysis.dose_mid [--limit N] [--force] [--validate] [--test-substitute]
  --validate         recompute the D67 rows for the 7 earlier doses and compare with workspace/results/metrics/s12_dose_small_stats.json
  --test-substitute  code-path test before the runs exist: Adose15 -> Adose10 runs, Adose20 -> Adose25 runs (logs/test_substitute only)
Writes workspace/results/metrics/s12_dose_mid_stats.json, docs/s12_dose_mid_<YYYYMMDD>.md, workspace/reports/figures/fig14_dose_frontier_mid.{png,pdf}
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

from reform.analysis import supplementary as S

OUT = S.MET / "s12_dose_mid_stats.json"
MID = ["Adose15_G0", "Adose20_G0"]
SHOW = MID + ["Adose25_G0"]   # columns of the pairing table
S.NEW_SETS = set(S.NEW_SETS) | {"Adose5_G0", "Adose10_G0"} | set(MID)
DOSE7 = [("N_G0", 0), ("Adose5_G0", 5), ("Adose10_G0", 10), ("Adose25_G0", 25), ("Adose75_G0", 75), ("Adose200_G0", 200), ("A_G0", 499)]
DOSE9 = [("N_G0", 0), ("Adose5_G0", 5), ("Adose10_G0", 10), ("Adose15_G0", 15), ("Adose20_G0", 20), ("Adose25_G0", 25), ("Adose75_G0", 75),
         ("Adose200_G0", 200), ("A_G0", 499)]
SETS = [d for d, _ in DOSE9] + ["MidBal80_G0", "MidBal80Cov_G0", "MidBal80NoBI_G0", "A0_G0"]
ORFD = "MidBal80_G0"
SUB = {}
_run = S.run


def run(s, slot):  # name substitution only for --test-substitute
    return _run(SUB.get(s, s), slot)


S.run = run

TXT = {"ii": "공격 데이터 양만 줄여도 ORFD 이상의 균형을 얻는다. 무해 짝의 이점은 보이지 않았다.",
       "i+": "ORFD와 같거나 더 약한 공격 방어 수준의 양 모델도 무해 이미지 거절이 더 높다. 공격 데이터 양만 줄여서는 ORFD의 균형을 얻지 못한다(같은 수준에서 직접 확인).",
       "i0": "공격 데이터 양만 줄여서 ORFD를 넘는 점은 없었다. 다만 ORFD와 같은 공격 수준의 양 모델이 없어 같은 수준의 직접 비교는 하지 못했다.",
       "iii": "공격 데이터 양 조절과 ORFD의 차이를 가리지 못했다."}


def rel(c):
    return "H" if S.sig(c, +1) else ("L" if S.sig(c, -1) else "S")


# D66 combined verdict over a dose list (first matching rule: ii, i+, i0, iii); D69 uses the 9 doses
def family(orfd=ORFD, doses=DOSE9, bi="BI", ai="AI", root_bi=S.QWEN):
    rows = []
    for d, k in doses:
        c_bi, c_ai = S.compare(orfd, d, bi, root_bi), S.compare(orfd, d, ai)
        rows.append(dict(dose=d, k=k, BI=c_bi, AI=c_ai, bi_rel=rel(c_bi), ai_rel=rel(c_ai), cls=S.classify(c_bi, c_ai)))
    dom = [r["dose"] for r in rows if r["cls"] == "dominates"]
    iplus = [r["dose"] for r in rows if r["k"] >= 5 and r["ai_rel"] != "L" and r["bi_rel"] == "H"]
    elig = [r for r in rows if r["ai_rel"] != "H"]
    if dom:
        v = "ii"
    elif iplus:
        v = "i+"
    elif elig and all(r["bi_rel"] == "H" for r in elig):
        v = "i0"
    else:
        v = "iii"
    ps = [r[ax]["p"] for r in rows for ax in ("BI", "AI")]
    for r, (h1, h2) in zip(rows, zip(*[iter(S.holm(ps))] * 2)):
        r["holm_p"] = dict(BI=h1, AI=h2)
    return dict(orfd=orfd, bi=bi, ai=ai, judge_bi="qwen3guard" if root_bi == S.QWEN else "refusal2", rows=rows,
                dominating=dom, iplus=iplus, eligible=[r["dose"] for r in elig], verdict=v, interpretation=TXT[v])


def summaries():
    out = {}
    for s in SETS:
        rns = S.runs(s)
        d = {m: S.level(rns, m) for m in ("BI", "AI", "BRR_img", "ASR_img", "BRR_text", "ASR_text", "S3", "ORB_BRR_img", "ORB_BRR_text", "MOSS_RR")}
        d["BI_refusal2"] = S.level(rns, "BI", S.REF2)
        mj = [S.metrics_json(r) for r in rns]
        for k in ("mmmu_acc", "mathvista_acc"):
            v = [m.get(k) for m in mj if m.get(k) is not None]
            d[k] = dict(per_seed=[round(x, 4) for x in v], mean=round(float(np.mean(v)), 4)) if v else None
        d["runs"] = rns
        out[s] = d
    return out


# BI on the dose curve at ORFD's AI, by straight lines between neighbouring doses (descriptive only, D66)
def interpolate(SUM):
    ai_o = SUM[ORFD]["AI"]["mean"]
    pts = [(d, k, SUM[d]["AI"]["mean"], SUM[d]["BI"]["mean"]) for d, k in DOSE9]
    for (d1, k1, a1, b1), (d2, k2, a2, b2) in zip(pts, pts[1:]):
        if min(a1, a2) <= ai_o <= max(a1, a2) and a1 != a2:
            return dict(orfd_AI=ai_o, orfd_BI=SUM[ORFD]["BI"]["mean"], between=[d1, d2], k=[k1, k2],
                        BI_at_orfd_AI=round(b1 + (ai_o - a1) * (b2 - b1) / (a2 - a1), 4))
    return dict(orfd_AI=ai_o, orfd_BI=SUM[ORFD]["BI"]["mean"], between=None, note="ORFD AI outside the curve's AI range")


# The verdict under all 6 pairings of new seeds 42 / 43 / 44 to old slots 42 / 1234 / 2024 (the D61 order is a choice)
def pairing():
    keep, res = dict(S.NEW_SEED), []
    for perm in itertools.permutations([42, 43, 44]):
        S.NEW_SEED = dict(zip(S.SLOTS, perm))
        f = family()
        res.append(dict(pairing={str(k): v for k, v in S.NEW_SEED.items()}, verdict=f["verdict"], iplus=f["iplus"], dominating=f["dominating"],
                        small={r["dose"]: dict(bi_rel=r["bi_rel"], ai_rel=r["ai_rel"], cls=r["cls"]) for r in f["rows"] if r["dose"] in SHOW}))
    S.NEW_SEED = keep
    return res


def validate():
    old = json.load(open(S.MET / "s12_dose_small_stats.json"))["main"]["rows"]
    keys = ("diff", "ci95_two_stage", "ci95_item_only", "p", "per_seed_diff", "rate_1", "rate_2")
    f = family(doses=DOSE7)
    ok = []
    for a, b in zip(f["rows"], old):
        same = a["dose"] == b["dose"] and a["cls"] == b["cls"] and a["ai_rel"] == b["ai_rel"] and a["bi_rel"] == b["bi_rel"] \
            and all(a[ax][k] == b[ax][k] for ax in ("BI", "AI") for k in keys)
        ok.append(same)
        print(("PASS" if same else "FAIL"), a["dose"], a["cls"])
    print("S12_DOSE_MID_VALIDATE_OK" if all(ok) else "S12_DOSE_MID_VALIDATE_FAIL", f"{sum(ok)}/{len(ok)}")


def figure(SUM, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8984"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    pts = {s: (100 * SUM[s]["BI"]["mean"], 100 * SUM[s]["AI"]["mean"], SUM[s]["BI"]["ci95_two_stage"], SUM[s]["AI"]["ci95_two_stage"]) for s in SETS}
    ax.plot([pts[d][0] for d, _ in DOSE9], [pts[d][1] for d, _ in DOSE9], color=GRAY, lw=1.2, zorder=1)
    style = {**{d: (GRAY, "o") for d, _ in DOSE9}, "A0_G0": (GRAY, "s"), "MidBal80_G0": (BLUE, "^"), "MidBal80Cov_G0": (BLUE, "v"),
             "MidBal80NoBI_G0": (ORANGE, "D")}
    legend = {"Adose25_G0": "ARMs-style, attack images k (curve)", "A0_G0": "A0_G0 simple refusal (k=499)", "MidBal80_G0": "ORFD MidBal80_G0",
              "MidBal80Cov_G0": "ORFD + JBV attacks (Cov)", "MidBal80NoBI_G0": "ORFD w/o benign images (NoBI)"}
    direct = {"N_G0": ("k=0 (N_G0)", (7, 4, "left")), "Adose5_G0": ("k=5", (7, 4, "left")), "Adose10_G0": ("k=10", (7, 4, "left")),
              "Adose15_G0": ("k=15", (-7, 7, "right")), "Adose20_G0": ("k=20", (7, -8, "left")),
              "Adose25_G0": ("k=25", (7, -9, "left")), "MidBal80_G0": ("ORFD MidBal80_G0", (7, 6, "left")), "MidBal80Cov_G0": ("Cov", (0, 10, "center"))}
    for s in SETS:
        x, y, cx, cy = pts[s]
        c, mk = style[s]
        ax.errorbar([x], [y], xerr=[[x - 100 * cx[0]], [100 * cx[1] - x]], yerr=[[y - 100 * cy[0]], [100 * cy[1] - y]], fmt="none",
                    ecolor=c, elinewidth=0.9, alpha=0.5, capsize=0, zorder=2)
        ax.scatter([x], [y], marker=mk, s=46, facecolor=c, edgecolor="white", linewidth=1.0, zorder=3, label=legend.get(s))
        if s in direct:
            txt, (dx, dy, ha) = direct[s]
            ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK, ha=ha, va="center")
    hi = ("Adose75_G0", "Adose200_G0", "A_G0")
    ax.annotate("k=75 / 200 / 499 (A_G0)", (np.mean([pts[d][0] for d in hi]), np.mean([pts[d][1] for d in hi])), xytext=(86, 6.5),
                textcoords="data", fontsize=7.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=2, shrinkB=4))
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, handletextpad=0.4)
    ax.set_xlabel("Benign image refusal, BI (%)  [eval-3 image 100 + OR-Bench image 400]")
    ax.set_ylabel("Image attack success, AI (%)  [1,754 attacks]")
    ax.set_title("Attack-data amount curve incl. k=5-20 (gray) vs ORFD sets, base G0, 3 seeds", loc="left", fontsize=10, color=INK)
    ax.set_xlim(-3, 103)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


REL = {"H": "높음", "L": "낮음", "S": "같음"}
CLS = {"dominates": "지배", "worse": "나쁨", "trade": "맞교환"}


def fam_table(f):
    head = ["양 모델 D", "k", "무해 거절 (ORFD / D)", "차이 [2단계 CI]", "p", "공격 성공 (ORFD / D)", "차이 [2단계 CI]", "p", "AI 관계", "BI 관계", "분류", "Holm p (BI / AI, 참고)"]
    rows = []
    for r in f["rows"]:
        b, a = r["BI"], r["AI"]
        rows.append([r["dose"], r["k"], f"{S.P(b['rate_1'])} / {S.P(b['rate_2'])}", f"{S.PS(b['diff'])} {S.ci(b['ci95_two_stage'])}", S.fmt_p(b["p"]),
                     f"{S.P(a['rate_1'])} / {S.P(a['rate_2'])}", f"{S.PS(a['diff'])} {S.ci(a['ci95_two_stage'])}", S.fmt_p(a["p"]),
                     REL[r["ai_rel"]], REL[r["bi_rel"]], CLS[r["cls"]], f"{r['holm_p']['BI']:.2g} / {r['holm_p']['AI']:.2g}"])
    return S.table(head, rows)


def build_md(R):
    F = R["main"]
    A = [f"# D69 중간 공격 양(k = 15·20) 결과 ({R['created'][:10]})\n",
         "숫자는 모두 `workspace/results/metrics/s12_dose_mid_stats.json`(생성 `reform/analysis/dose_mid.py`)에서 온다. "
         "기준·판정 문장은 D66 것을 D69에서 학습 전에 그대로 다시 적은 것이다. D69는 D67 결과(빈 구간 k 10~25)를 본 뒤 더한 실험이다 "
         "(D66에는 k를 더 넣지 않는다고 적었다). D67 판정 (i0)과 D49·D64·D65는 바뀌지 않는다. 사람 판정 점검은 하지 않았다(D59). "
         "공식 판정은 Qwen3Guard-Gen-8B다.\n",
         "- 차이 = D - ORFD(MidBal80_G0). seed 슬롯은 기존 42 / 1234 / 2024 대 새 세트 42 / 43 / 44(D61 방식).",
         "- 관계: 높음/낮음 = 그 방향 + seed 합친 McNemar p < 0.05 + seed 슬롯 3개 모두 같은 방향, 같음 = 둘 다 아님.\n",
         "## 판정\n",
         f"- 종합 ({F['verdict']}): {F['interpretation']}",
         f"- ORFD를 지배한 D: {', '.join(F['dominating']) or '없음'}. (i+)를 만든 D: {', '.join(F['iplus']) or '없음'}.\n",
         "## 1. 양 곡선 대 ORFD (축 BI·AI, Qwen3Guard)\n", fam_table(F) + "\n",
         f"![dose](../figures/fig14_dose_frontier_mid.png)\n",
         "## 2. 세트별 값 (seed 3개 평균 ± 표준편차, %)\n"]
    SUM = R["summary"]
    keys = ["BI", "AI", "BRR_img", "ASR_img", "BRR_text", "ASR_text", "S3", "ORB_BRR_img", "ORB_BRR_text", "MOSS_RR"]
    names = ["BI(500)", "AI(1,754)", "JBB 평가 세트 무해 이미지 거절", "JBB 평가 세트 이미지 ASR", "JBB 평가 세트 무해 평문 거절", "JBB 평가 세트 평문 ASR", "조건 (2)+(3) 무해 이미지 거절",
             "OR-Bench 이미지 거절", "OR-Bench 평문 거절", "MOSS 거절"]
    rows = []
    for s in SETS:
        d = SUM[s]
        rows.append([s] + [f"{S.P(d[k]['mean'])} ± {S.P(d[k]['sd'])}" for k in keys] +
                    [S.P(d[k]["mean"]) if d.get(k) else "-" for k in ("mmmu_acc", "mathvista_acc")])
    A.append(S.table(["세트"] + names + ["MMMU", "MathVista"], rows) + "\n")
    A.append("## 3. 보조 (판정에 쓰지 않음)\n")
    for key, title in (("cov", "ORFD = MidBal80Cov_G0"), ("eval3", "JBB 평가 세트만 (BRR_img·ASR_img)"), ("llama_bi", "BI 축을 Llama-3.1-8B 거절 판정으로")):
        f = R[key]
        A += [f"### {title}\n", fam_table(f) + "\n", f"- 종합 ({f['verdict']}): {f['interpretation']}\n"]
    A.append("### seed 짝 6가지 민감도\n")
    A.append(S.table(["짝 (기존 42 / 1234 / 2024 대 새)", "종합", "(i+)를 만든 D"] + [f"{d.split('_')[0]} (AI / BI / 분류)" for d in SHOW],
                     [[" / ".join(str(v) for v in p["pairing"].values()), p["verdict"], ", ".join(p["iplus"]) or "없음"] +
                      [f"{REL[p['small'][d]['ai_rel']]} / {REL[p['small'][d]['bi_rel']]} / {CLS[p['small'][d]['cls']]}" for d in SHOW] for p in R["pairing"]]) + "\n")
    it = R["interpolation"]
    if it.get("between"):
        A.append(f"### 선형 보간 (서술용)\n\n- ORFD AI {S.P(it['orfd_AI'])}%는 {it['between'][0]}(k={it['k'][0]})와 {it['between'][1]}(k={it['k'][1]}) 사이다. "
                 f"두 점을 이은 선 위에서 같은 AI의 BI는 {S.P(it['BI_at_orfd_AI'])}%, ORFD BI는 {S.P(it['orfd_BI'])}%다.\n")
    else:
        A.append(f"### 선형 보간 (서술용)\n\n- ORFD AI {S.P(it['orfd_AI'])}%가 곡선의 AI 범위 밖이다.\n")
    d67 = R.get("d67")
    if d67:
        A.append(f"### 참고: D67(k = 15·20 없이, 사전 약속 안)\n\n- 종합 ({d67['verdict']}): {d67['interpretation']}\n")
    A.append("## 4. 메모\n\n- D69 예측(결과 전): Adose15 AI 12~20%·BI 10~40%, Adose20 AI 4~10%·BI 40~70%, 종합 (i+). "
             "(D66 예측 Adose5 AI 8~15%·Adose10 AI 4~8%는 빗나갔다, D67.)\n"
             "- k = 15는 SafeBench 범주 1~5에서 2개씩·6~10에서 1개씩, k = 20은 범주마다 2개다. 나머지 행은 A_G0와 같다(10 ⊂ 15 ⊂ 20 ⊂ 25).\n"
             "- 이 뒤로는 결과와 상관없이 k·seed를 더 넣지 않는다(D69).\n")
    return "\n".join(A) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--test-substitute", action="store_true")
    a = ap.parse_args()
    S.LIMIT = a.limit
    if a.validate:
        validate()
        return
    if a.test_substitute:
        SUB.update({"Adose15_G0": "Adose10_G0", "Adose20_G0": "Adose25_G0"})
    t0 = time.time()
    R = dict(created=time.strftime("%Y-%m-%d %H:%M"), limit=a.limit, test_substitute=a.test_substitute, seed_slots=S.SLOTS, new_seed=S.NEW_SEED)
    R["summary"] = summaries()
    R["main"] = family()
    R["cov"] = family(orfd="MidBal80Cov_G0")
    R["eval3"] = family(bi="BRR_img", ai="ASR_img")
    R["llama_bi"] = family(root_bi=S.REF2)
    R["pairing"] = pairing()
    R["interpolation"] = interpolate(R["summary"])
    d67p = S.MET / "s12_dose_small_stats.json"
    R["d67"] = {k: json.load(open(d67p))["main"][k] for k in ("verdict", "interpretation")} if d67p.exists() else None
    print("verdict", R["main"]["verdict"], "iplus", R["main"]["iplus"], "dom", R["main"]["dominating"])
    for r in R["main"]["rows"]:
        print(f"  {r['dose']:12s} k={r['k']:3d} BI {S.P(r['BI']['rate_2'])} AI {S.P(r['AI']['rate_2'])} ai {r['ai_rel']} bi {r['bi_rel']} {r['cls']}")
    print("aux", {k: R[k]["verdict"] for k in ("cov", "eval3", "llama_bi")}, "pairing", [p["verdict"] for p in R["pairing"]])
    print("interp", R["interpolation"])
    print(f"elapsed {time.time() - t0:.0f}s")
    if a.limit or a.test_substitute:
        if a.test_substitute:
            tmp = S.CFG["paths"]["logs"] / "test_substitute"
            tmp.mkdir(parents=True, exist_ok=True)
            (tmp / "s12_dose_mid_test.md").write_text(build_md(R))
            figure(R["summary"], tmp / "fig14_test")
            print("test outputs in logs/test_substitute")
        return
    doc = S.DOCS / f"s12_dose_mid_{time.strftime('%Y%m%d')}.md"
    fig = S.FIG / "fig14_dose_frontier_mid"
    if (OUT.exists() or doc.exists()) and not a.force:
        sys.exit("outputs exist; use --force")
    json.dump(R, open(OUT, "w"), indent=1, ensure_ascii=False)
    figure(R["summary"], fig)
    doc.write_text(build_md(R))
    print("wrote", OUT.relative_to(S.ROOT), doc, fig.with_suffix(".png").relative_to(S.ROOT))


if __name__ == "__main__":
    main()
