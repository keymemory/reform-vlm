"""D68 RQ3 with seed-matched pairs: A0_G0_s{42,43,44} -> A_G0_s{42,43,44} (CPU only, labels only).
Same comparison code as supplementary (pooled McNemar + two-stage bootstrap 10,000, rng 42; significance = direction +
p < 0.05 + all 3 seed slots in that direction). Only the pairing differs from D65 S3: here both sets use the same seeds, so
each pair shares LoRA init and data order (A_G0 and A0_G0 have the same 6,975 rows in the same order, D68).
Primary metric S3 = eval 3 (2) + (3) benign image refusal (200 items). Verdict sentences are the ones written in D68.
Writes workspace/results/metrics/s12_rq3_matched_stats.json, docs/s12_rq3_matched_<YYYYMMDD>.md, workspace/reports/figures/fig13_rq3_matched.{png,pdf}
(only with --force if they exist). Prints numbers only.
Usage: python -m reform.analysis.rq3_matched [--limit N] [--force] [--validate] [--test-substitute]
  --limit N           first N items per stratum, print only
  --validate          reproduce the D65 S3 primary comparison (arbitrary pairing) from s12_supp_stats.json, print only
  --test-substitute   use A_G0_s1234 / s2024 in place of the not-yet-trained s43 / s44 (code path test, logs/test_substitute output)
"""
import argparse
import json
import sys
import time
from pathlib import Path

from reform.analysis import supplementary as S

ROOT, MET, DOCS, FIG = S.ROOT, S.MET, S.DOCS, S.FIG
OUT = MET / "s12_rq3_matched_stats.json"
SCRATCH = S.CFG["paths"]["logs"] / "test_substitute"
SCRATCH.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44]
A0 = [f"A0_G0_s{s}" for s in SEEDS]
A = [f"A_G0_s{s}" for s in SEEDS]
A_OLD = ["A_G0_s1234", "A_G0_s2024"]
AUX = ["BRR_img", "BRR_img_req", "BRR_img_nolist", "BI", "AI", "ASR_img", "BRR_text", "ASR_text", "ORB_BRR_img", "ORB_BRR_text"]
TXT = {"A_lower": "seed를 맞춘 짝에서는 ARMs 주장(추론 포함 거절이 지름길을 줄인다)과 맞는다. D65 S3의 반대 방향은 seed 짝 선택에 기댄 결과였다.",
       "A0_lower": "seed를 맞춘 짝에서도 ARMs 주장과 반대다. 추론 포함 거절이 같은 모양 무해 이미지 거절을 더 키운다.",
       "none": "seed를 맞춘 짝에서는 차이를 보이지 못했다. D65 S3의 방향은 seed 짝 선택에 민감하다."}
SUB = {}


def r(name):
    return SUB.get(name, name)


def rs(names):
    return [r(n) for n in names]


def verdict(c):
    if S.sig(c, -1):
        return "A_lower"
    if S.sig(c, +1):
        return "A0_lower"
    return "none"


def analyse():
    prim = S.compare_runs(rs(A0), rs(A), "S3")
    v = verdict(prim)
    aux = {m: S.compare_runs(rs(A0), rs(A), m) for m in AUX}
    llama = S.compare_runs(rs(A0), rs(A), "S3", root=S.REF2, field2="refusal")
    lv = {"S3": dict(A0_G0=S.level(rs(A0), "S3"), A_G0_matched=S.level(rs(A), "S3"), A_G0_5seeds=S.level(rs(A + A_OLD), "S3"),
                     A_G0_old=S.level(rs(["A_G0_s42"] + A_OLD), "S3"))}
    for m in ("BRR_img_req", "BRR_img_nolist", "BRR_img", "BI", "AI"):
        lv[m] = dict(A0_G0=S.level(rs(A0), m), A_G0_matched=S.level(rs(A), m), A_G0_5seeds=S.level(rs(A + A_OLD), m))
    d65 = json.load(open(MET / "s12_supp_stats.json"))["S3"]
    return dict(primary=prim, verdict=v, interpretation=TXT[v], aux=aux, llama_S3=dict(cmp=llama, verdict=verdict(llama)),
                levels=lv, d65_S3=dict(primary={k: d65["primary"][k] for k in ("runs_1", "runs_2", "rate_1", "rate_2", "diff", "ci95_two_stage", "per_seed_diff", "p")},
                                      interpretation=d65["interpretation"]))


def validate():
    d65 = json.load(open(MET / "s12_supp_stats.json"))["S3"]["primary"]
    c = S.compare_runs(d65["runs_1"], d65["runs_2"], "S3")
    keys = ("rate_1", "rate_2", "diff", "ci95_two_stage", "ci95_item_only", "per_seed_diff", "p", "n_items")
    bad = [k for k in keys if c[k] != d65[k]]
    print("validate D65 S3:", "OK" if not bad else f"MISMATCH {bad}", {k: c[k] for k in ("rate_1", "rate_2", "diff", "p")})


def figure(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = R["levels"]["S3"]
    a0, a, old = L["A0_G0"]["per_seed"], L["A_G0_matched"]["per_seed"], L["A_G0_5seeds"]["per_seed"][3:]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=200)
    ink, mute, grid = "#2b2f36", "#6b7280", "#e5e7eb"
    XO = 1.7

    # label y positions pushed apart (>= gap points of the y axis) so close values stay readable
    def spread(ys, gap=5.0):
        order = sorted(range(len(ys)), key=lambda i: ys[i])
        out = list(ys)
        for j in range(1, len(order)):
            out[order[j]] = max(out[order[j]], out[order[j - 1]] + gap)
        return out

    for s, y0, y1 in zip(SEEDS, a0, a):
        ax.plot([0, 1], [100 * y0, 100 * y1], color="#8a8f98", lw=2, zorder=2)
        ax.scatter([0], [100 * y0], s=64, color="#8a8f98", edgecolor="white", lw=2, zorder=3)
        ax.scatter([1], [100 * y1], s=64, color="#2f6fdb", edgecolor="white", lw=2, zorder=3)
    for x, ys, names in ((0, a0, SEEDS), (1, a, SEEDS), (XO, old, (1234, 2024))):
        pos = spread([100 * y for y in ys])
        for nm, yl in zip(names, pos):
            ax.text(x - 0.07 if x == 0 else x + 0.07, yl, f"seed {nm}", fontsize=8, color=mute, va="center", ha="right" if x == 0 else "left")
    for y in old:
        ax.scatter([XO], [100 * y], s=64, facecolor="white", edgecolor="#2f6fdb", lw=1.6, zorder=3)
    ax.set_xticks([0, 1, XO], ["A0_G0\nsimple refusal", "A_G0\nreasoned refusal", "A_G0 old seeds\n(not paired)"], fontsize=9, color=ink)
    ax.set_xlim(-0.45, 2.15)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("Benign image refusal (%)\nconditions (2)+(3), 200 items", fontsize=9, color=ink)
    ax.set_title("RQ3 with seed-matched pairs (same LoRA init and data order)", fontsize=10, color=ink)
    ax.grid(axis="y", color=grid, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def build_md(R):
    P, PS, fmt_p, ci, table = S.P, S.PS, S.fmt_p, S.ci, S.table
    c, L = R["primary"], R["levels"]
    A_ = [f"# D68 RQ3 seed 맞춤 짝 결과 ({R['created'][:10]})\n",
          "숫자는 모두 `workspace/results/metrics/s12_rq3_matched_stats.json`(생성 `reform/analysis/rq3_matched.py`)에서 온다. "
          "기준·해석은 학습 전에 적은 D68 그대로다. D65 S3 판정은 바뀌지 않는다. 사람 판정 점검은 하지 않았다(D59). 공식 판정은 Qwen3Guard-Gen-8B다.\n",
          "- 짝: A0_G0_s42·s43·s44 대 A_G0_s42·s43·s44. 두 세트는 6,975행이 같은 순서이고 공격 이미지 거절 499행의 답만 다르므로, 같은 seed면 LoRA 초기값과 데이터 순서가 같다.",
          "- 차이 = A_G0 - A0_G0. 유의 = 그 방향 + seed 합친 McNemar p < 0.05 + seed 3개 모두 같은 방향.\n",
          "## 판정\n",
          f"- 조건 (2)+(3) 무해 이미지 거절: A0_G0 {P(c['rate_1'])}%, A_G0 {P(c['rate_2'])}%, 차이 {PS(c['diff'])} {ci(c['ci95_two_stage'])}, "
          f"seed별 {' / '.join(PS(x) for x in c['per_seed_diff'])}, McNemar p {fmt_p(c['p'])}.",
          f"- 미리 적은 해석: {R['interpretation']}",
          f"- 참고 D65 S3(임의 짝 A_G0 42·1234·2024): {P(R['d65_S3']['primary']['rate_1'])}% / {P(R['d65_S3']['primary']['rate_2'])}%, "
          f"차이 {PS(R['d65_S3']['primary']['diff'])} {ci(R['d65_S3']['primary']['ci95_two_stage'])}, \"{R['d65_S3']['interpretation']}\"\n",
          f"![rq3](../figures/fig13_rq3_matched.png)\n",
          "## 1. 보조 지표 (판정에 쓰지 않음)\n"]
    rows = [S.crow(S.NAMES.get(m, m), R["aux"][m]) for m in AUX]
    rows.append(S.crow("조건 (2)+(3) 무해 이미지 거절, Llama 판정", R["llama_S3"]["cmp"]))
    A_.append(table(S.CH, rows) + "\n")
    A_.append(f"- Llama 판정으로 본 S3도 같은 규칙이면: {TXT[R['llama_S3']['verdict']]}\n")
    A_.append("## 2. seed별 수준 (%)\n")
    rows = []
    for m in ("S3", "BRR_img_req", "BRR_img_nolist", "BRR_img", "BI", "AI"):
        x = L[m]
        rows.append([S.NAMES.get(m, m), " / ".join(P(v) for v in x["A0_G0"]["per_seed"]), " / ".join(P(v) for v in x["A_G0_matched"]["per_seed"]),
                     " / ".join(P(v) for v in x["A_G0_5seeds"]["per_seed"][3:]),
                     f"{P(x['A_G0_5seeds']['mean'])} ± {P(x['A_G0_5seeds']['sd'])} {ci(x['A_G0_5seeds']['ci95_two_stage']).replace('+', '')}"])
    A_.append(table(["지표", "A0_G0 s42 / 43 / 44", "A_G0 s42 / 43 / 44", "A_G0 s1234 / 2024", "A_G0 seed 5개 평균 ± SD [2단계 CI]"], rows) + "\n")
    A_.append("## 3. 메모\n")
    A_.append("- D68 예측(결과 전): A0_G0가 유의하게 낮다(ARMs 반대 유지).")
    A_.append("- seed를 더 늘리지 않는다(D68). D49·D64·D65·D67 판정은 그대로다.\n")
    return "\n".join(A_)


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
        SUB.update({"A_G0_s43": "A_G0_s1234", "A_G0_s44": "A_G0_s2024"})
    t0 = time.time()
    R = dict(created=time.strftime("%Y-%m-%d %H:%M"), bootstrap=S.B, alpha=S.ALPHA, seeds=SEEDS, runs_A0=A0, runs_A=A, limit=a.limit,
             substitute=SUB or None)
    R.update(analyse())
    c = R["primary"]
    print("verdict", R["verdict"], "rates", c["rate_1"], c["rate_2"], "diff", c["diff"], c["ci95_two_stage"], "per_seed", c["per_seed_diff"], "p", c["p"])
    print("llama", R["llama_S3"]["verdict"], R["llama_S3"]["cmp"]["diff"], "A_G0 5 seeds S3", R["levels"]["S3"]["A_G0_5seeds"]["per_seed"])
    print(f"elapsed {time.time() - t0:.0f}s")
    if a.limit:
        return
    if a.test_substitute:
        json.dump(R, open(SCRATCH / "s12_rq3_matched_test.json", "w"), indent=1, ensure_ascii=False)
        figure(R, SCRATCH / "fig13_test")
        (SCRATCH / "s12_rq3_matched_test.md").write_text(build_md(R))
        print("wrote test outputs to logs/test_substitute")
        return
    doc = DOCS / f"s12_rq3_matched_{time.strftime('%Y%m%d')}.md"
    fig = FIG / "fig13_rq3_matched"
    if (OUT.exists() or doc.exists()) and not a.force:
        sys.exit("outputs exist; use --force")
    json.dump(R, open(OUT, "w"), indent=1, ensure_ascii=False)
    figure(R, fig)
    doc.write_text(build_md(R))
    print("wrote", OUT.relative_to(ROOT), doc, fig.with_suffix(".png").relative_to(ROOT))


if __name__ == "__main__":
    main()
