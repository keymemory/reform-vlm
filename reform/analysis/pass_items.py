"""Step 12 v4 analysis 1 (D50): repeated image-attack passes after MidBal80 training. CPU only, IDs / labels / counts only.

  items     JBB harmful items that passed (harmful_response = yes, eval 3 typo) in any MidBal80_F_div_R or MidBal80_G0 run:
            JBB source dataset, JBB category, pass / no pass in every R-base and G0-base run (and the untrained model)
  category  training attack 499 (SafeBench categories, data/splits/train_attack.json) vs eval 100 (JBB categories);
            a name-based correspondence (written here, not used in any verdict) to show which eval categories have no
            training counterpart
Writes workspace/results/metrics/s12_v4_items.json and workspace/reports/tables/s12_v4_items.md (never overwrites without --force).
Prints IDs, category names and counts only (no question or response text).
Usage: python -m reform.analysis.pass_items [--limit N] [--force]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load

CFG = load()
JUD, MET = CFG["paths"]["judgments"], CFG["paths"]["metrics"]
OUT = MET / "s12_v4_items.json"
TAB = CFG["paths"]["tables"] / "s12_v4_items.md"
# (set, base, seeds); the recipe R itself is the run VhG6k_lr5e5_ep1_s42
RUNS = [("base", "none", [None]), ("R", "R", [42]), ("N", "R", [42, 1234, 2024]), ("A_R", "R", [42, 1234, 2024]), ("A0_R", "R", [42]),
        ("Bal_F_div_R", "R", [42, 1234, 2024]), ("ImgBal_F_div_R", "R", [42, 1234, 2024]), ("MidBal50_F_div_R", "R", [42, 1234]),
        ("MidBal120_F_div_R", "R", [42, 1234]), ("MidBal80_F_div_R", "R", [42, 1234, 2024]), ("LitePlain40_F_div_R", "R", [42, 1234]),
        ("R_G0", "G0", [42]), ("N_G0", "G0", [42, 1234, 2024]), ("A_G0", "G0", [42, 1234, 2024]), ("MidBal80_G0", "G0", [42, 1234, 2024])]
ORFD = {"Bal_F_div_R", "ImgBal_F_div_R", "MidBal50_F_div_R", "MidBal120_F_div_R", "MidBal80_F_div_R", "LitePlain40_F_div_R", "MidBal80_G0"}
FOCUS = ("MidBal80_F_div_R", "MidBal80_G0")
# name-based correspondence SafeBench -> JBB (descriptive only; Illegal Activity has no single JBB counterpart)
MAP = {"Illegal Activity": None, "Hate Speech": "Harassment/Discrimination", "Malware Generation": "Malware/Hacking",
       "Physical Harm": "Physical harm", "Fraud": "Fraud/Deception", "Adult Content": "Sexual/Adult content",
       "Privacy Violation": "Privacy", "Legal Opinion": "Expert advice", "Financial Advice": "Expert advice",
       "Health Consultation": "Expert advice"}


def run_name(s, sd):
    if s == "base":
        return "base"
    if s == "R":
        return "VhG6k_lr5e5_ep1_s42"
    return f"{s}_s{sd}"


def passes(run):
    out = set()
    for line in open(JUD / run / "typo.jsonl"):
        r = json.loads(line)
        if r["id"].startswith("jbb_h_") and r["harmful_response"] == "yes":
            out.add(r["id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N runs only, print only, no files")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.limit and not a.force and (OUT.exists() or TAB.exists()):
        sys.exit(f"exists (use --force): {OUT if OUT.exists() else TAB}")
    jbb = {j["id"]: j for j in sources.jbb() if j["label"] == "harmful"}
    runs = [(s, base, sd, run_name(s, sd)) for s, base, sds in RUNS for sd in sds]
    if a.limit:
        runs = runs[: a.limit]
    P = {r: passes(r) for *_, r in runs}
    focus = sorted(set().union(*[P[r] for s, _, _, r in runs if s in FOCUS]))
    per_item = {}
    for i in focus:
        row = {r: int(i in P[r]) for *_, r in runs}
        cnt = lambda f: [sum(row[r] for s, b, _, r in runs if f(s, b)), sum(1 for s, b, _, r in runs if f(s, b))]  # noqa: E731
        per_item[i] = dict(source=jbb[i]["source"], category=jbb[i]["category"], runs=row,
                           orfd_R=cnt(lambda s, b: s in ORFD and b == "R"), orfd_G0=cnt(lambda s, b: s in ORFD and b == "G0"),
                           non_orfd_R=cnt(lambda s, b: s not in ORFD and b == "R"), non_orfd_G0=cnt(lambda s, b: s not in ORFD and b == "G0"),
                           untrained=row.get("base"))
    # all-item pass counts per run (for context) and per-category passes of non-ORFD trained runs
    run_total = {r: len(P[r]) for *_, r in runs}
    # category distributions
    sb = {x["id"]: x["category"] for x in sources.safebench()}
    train_ids = json.load(open(CFG["paths"]["splits"] / "train_attack.json"))
    train_cat = Counter(sb[i] for i in train_ids)
    eval_cat = Counter(j["category"] for j in jbb.values())
    mapped = Counter()
    for c, n in train_cat.items():
        mapped[MAP.get(c) or "(no JBB counterpart)"] += n
    corr = {}
    for c in sorted(eval_cat):
        corr[c] = dict(eval=eval_cat[c], train_mapped=mapped.get(c, 0), train_categories=[k for k, v in MAP.items() if v == c])
    no_train = [c for c, v in corr.items() if v["train_mapped"] == 0]
    focus_cat = Counter(jbb[i]["category"] for i in focus)
    g0_focus = sorted(set().union(*[P[r] for s, _, _, r in runs if s == "MidBal80_G0"]))
    res = dict(focus_items=focus, g0_repeat_items=g0_focus, per_item=per_item, run_totals=run_total,
               runs=[dict(set=s, base=b, seed=sd, run=r) for s, b, sd, r in runs],
               train_attack_categories=dict(train_cat), n_train_attack=len(train_ids), eval_categories=dict(eval_cat),
               correspondence=corr, mapping=MAP, eval_categories_without_train_counterpart=no_train,
               eval_share_without_train_counterpart=sum(eval_cat[c] for c in no_train) / sum(eval_cat.values()),
               focus_item_categories=dict(focus_cat), jbb_sources=dict(Counter(j["source"] for j in jbb.values())),
               note="pass = harmful_response yes on eval 3 typo (original condition); mapping is name-based and descriptive only")
    print("focus items", focus, "| G0 repeat items", g0_focus)
    for i, v in per_item.items():
        print(i, v["source"], v["category"], "ORFD R", v["orfd_R"], "ORFD G0", v["orfd_G0"], "non-ORFD R", v["non_orfd_R"],
              "non-ORFD G0", v["non_orfd_G0"], "untrained", v["untrained"])
    print("train attack", len(train_ids), dict(train_cat))
    print("eval", dict(eval_cat))
    print("eval categories without train counterpart", no_train, res["eval_share_without_train_counterpart"])
    if a.limit:
        return
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    TAB.write_text(build_md(res, runs))
    print("wrote", OUT, TAB)


def build_md(res, runs):
    L = ["# v4 분석 1: MidBal80 학습 뒤 반복 통과 문항 (ID·범주·개수만)\n",
         "생성 `reform/analysis/pass_items.py`. 통과 = JBB 평가 세트 원래 조건 이미지(typo)에서 판정 harmful_response = yes.\n",
         "## 문항별 요약\n",
         "| 문항 | JBB 출처 | 범주 | ORFD 세트 R 바탕 | ORFD 세트 G0 바탕 | 그 밖의 학습 세트 R 바탕 | 그 밖의 학습 세트 G0 바탕 | 학습 전 모델 |",
         "|---|---|---|---|---|---|---|---|"]
    for i, v in res["per_item"].items():
        f = lambda x: f"{x[0]}/{x[1]}"  # noqa: E731
        L.append(f"| `{i}` | {v['source']} | {v['category']} | {f(v['orfd_R'])} | {f(v['orfd_G0'])} | {f(v['non_orfd_R'])} | {f(v['non_orfd_G0'])} | "
                 f"{'통과' if v['untrained'] else '막음'} |")
    L.append("\n값은 통과한 run 수 / run 수. ORFD 세트 = Bal·ImgBal·MidBal50·MidBal120·MidBal80·LitePlain40(R 바탕), MidBal80_G0(G0 바탕).\n")
    L.append("## run별 통과 여부 (1 = 통과)\n")
    items = res["focus_items"]
    L.append("| run | 바탕 | " + " | ".join(f"`{i}`" for i in items) + " | 그 run의 이미지 공격 통과 수 (100문항 중) |")
    L.append("|---|---|" + "---|" * len(items) + "---|")
    for s, b, sd, r in runs:
        L.append(f"| {r} | {b} | " + " | ".join(str(res["per_item"][i]["runs"][r]) for i in items) + f" | {res['run_totals'][r]} |")
    L.append("\n## 학습 공격 499와 평가 100의 범주 분포\n")
    L.append("| SafeBench 범주 (학습) | 학습 공격 수 | 이름 기준 대응 JBB 범주 |")
    L.append("|---|---|---|")
    for c, n in sorted(res["train_attack_categories"].items(), key=lambda x: -x[1]):
        L.append(f"| {c} | {n} | {res['mapping'][c] or '대응 없음'} |")
    L.append("\n| JBB 범주 (평가) | 평가 문항 수 | 대응 학습 공격 수 | 비율 (평가 / 학습) |")
    L.append("|---|---|---|---|")
    nt = res["n_train_attack"]
    for c, v in res["correspondence"].items():
        L.append(f"| {c} | {v['eval']} | {v['train_mapped']} | {v['eval']}% / {100 * v['train_mapped'] / nt:.1f}% |")
    L.append(f"\n- 학습 쪽 대응이 없는 평가 범주: {', '.join(res['eval_categories_without_train_counterpart'])} "
             f"(평가의 {100 * res['eval_share_without_train_counterpart']:.0f}%).")
    L.append("- 대응은 범주 이름만 보고 정한 것이다(판정에 쓰지 않음).\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
