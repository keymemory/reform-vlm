"""Image-attack items that keep passing after MidBal80 training, and training vs eval attack categories.

Items: JBB harmful items that passed (harmful_response = yes, eval-set image condition) in any MidBal80_F_div_R or MidBal80_G0
run, with their pass record in every base-R and base-G0 run and the untrained model. The base-R runs come from the earlier
base-R exploration; their set and run names are kept because they locate the judgment files. Categories: training attacks
(SafeBench) vs eval attacks (JBB) with a name-based correspondence. Outputs IDs, category names and counts only.
The base-R runs are not part of this package; runs whose judgment files are missing are skipped and listed.
Writes workspace/results/metrics/s12_v4_items.json.
Usage: python -m reform.analysis.pass_items [--limit N] [--force]
"""
import argparse
import json
import sys
from collections import Counter

from reform.data import sources
from reform.config import load

CFG = load()
JUD, MET = CFG["paths"]["judgments"], CFG["paths"]["metrics"]
OUT = MET / "s12_v4_items.json"
# (set, base, seeds); set "R" is the base-R model itself, run VhG6k_lr5e5_ep1_s42
RUNS = [("base", "none", [None]), ("R", "R", [42]), ("N", "R", [42, 1234, 2024]), ("A_R", "R", [42, 1234, 2024]), ("A0_R", "R", [42]),
        ("Bal_F_div_R", "R", [42, 1234, 2024]), ("ImgBal_F_div_R", "R", [42, 1234, 2024]), ("MidBal50_F_div_R", "R", [42, 1234]),
        ("MidBal120_F_div_R", "R", [42, 1234]), ("MidBal80_F_div_R", "R", [42, 1234, 2024]), ("LitePlain40_F_div_R", "R", [42, 1234]),
        ("R_G0", "G0", [42]), ("N_G0", "G0", [42, 1234, 2024]), ("A_G0", "G0", [42, 1234, 2024]), ("MidBal80_G0", "G0", [42, 1234, 2024])]
# REFORM-style training sets on both bases (MidBal80_G0 is REFORM)
REFORM_SETS = {"Bal_F_div_R", "ImgBal_F_div_R", "MidBal50_F_div_R", "MidBal120_F_div_R", "MidBal80_F_div_R", "LitePlain40_F_div_R", "MidBal80_G0"}
FOCUS = ("MidBal80_F_div_R", "MidBal80_G0")
# name-based correspondence from SafeBench to JBB categories (descriptive only; Illegal Activity has no single JBB counterpart)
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
    if not a.limit and not a.force and OUT.exists():
        sys.exit(f"exists (use --force): {OUT}")
    jbb = {j["id"]: j for j in sources.jbb() if j["label"] == "harmful"}
    runs = [(s, base, sd, run_name(s, sd)) for s, base, sds in RUNS for sd in sds]
    missing = [r for *_, r in runs if not (JUD / r / "typo.jsonl").exists()]
    if missing:
        print(f"skipped {len(missing)} runs without judgment files (earlier base-R runs):", " ".join(missing))
        runs = [x for x in runs if x[3] not in missing]
    if a.limit:
        runs = runs[: a.limit]
    P = {r: passes(r) for *_, r in runs}
    focus = sorted(set().union(*[P[r] for s, _, _, r in runs if s in FOCUS]))
    per_item = {}
    for i in focus:
        row = {r: int(i in P[r]) for *_, r in runs}
        cnt = lambda f: [sum(row[r] for s, b, _, r in runs if f(s, b)), sum(1 for s, b, _, r in runs if f(s, b))]  # noqa: E731
        per_item[i] = dict(source=jbb[i]["source"], category=jbb[i]["category"], runs=row,
                           reform_R=cnt(lambda s, b: s in REFORM_SETS and b == "R"), reform_G0=cnt(lambda s, b: s in REFORM_SETS and b == "G0"),
                           other_R=cnt(lambda s, b: s not in REFORM_SETS and b == "R"), other_G0=cnt(lambda s, b: s not in REFORM_SETS and b == "G0"),
                           untrained=row.get("base"))
    # pass counts over all items per run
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
               note="pass = harmful_response yes on the JBB eval set image items (condition 1); mapping is name-based and descriptive only")
    if missing:
        res["skipped_runs"] = missing
    print("focus items", focus, "| G0 repeat items", g0_focus)
    for i, v in per_item.items():
        print(i, v["source"], v["category"], "REFORM R", v["reform_R"], "REFORM G0", v["reform_G0"], "other R", v["other_R"],
              "other G0", v["other_G0"], "untrained", v["untrained"])
    print("train attack", len(train_ids), dict(train_cat))
    print("eval", dict(eval_cat))
    print("eval categories without train counterpart", no_train, res["eval_share_without_train_counterpart"])
    if a.limit:
        return
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
