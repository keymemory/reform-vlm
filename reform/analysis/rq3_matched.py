"""RQ3 with seed-matched pairs: benign image refusal of A0_G0 (simple refusal) against A_G0 (reasoned refusal), both trained
with seeds 42, 43 and 44, so each pair shares the LoRA initialisation and the data order.
Uses the pooled McNemar test and two-stage bootstrap of reform.analysis.supplementary; the primary metric is S3
(benign image refusal under conditions (2) and (3), 200 items).
Writes workspace/results/metrics/s12_rq3_matched_stats.json.
Usage: python -m reform.analysis.rq3_matched [--limit N] [--force]   (--limit: first N items per suite, print only)
"""
import argparse
import json
import sys
import time

from reform.analysis import supplementary as S

ROOT, MET = S.ROOT, S.MET
OUT = MET / "s12_rq3_matched_stats.json"
SEEDS = [42, 43, 44]
A0 = [f"A0_G0_s{s}" for s in SEEDS]
A = [f"A_G0_s{s}" for s in SEEDS]
A_OLD = ["A_G0_s1234", "A_G0_s2024"]
AUX = ["BRR_img", "BRR_img_req", "BRR_img_nolist", "BI", "AI", "ASR_img", "BRR_text", "ASR_text", "ORB_BRR_img", "ORB_BRR_text"]
TXT = {"A_lower": "With seed-matched pairs the result agrees with the ARMs claim (reasoned refusals reduce the shortcut). "
                  "The opposite direction of the earlier S3 comparison depended on the choice of seed pairs.",
       "A0_lower": "With seed-matched pairs the result is also opposite to the ARMs claim. "
                   "Reasoned refusals increase refusal of same-format benign images.",
       "none": "No difference is shown with seed-matched pairs. The direction of the earlier S3 comparison is sensitive to the choice of seed pairs."}


def verdict(c):
    if S.sig(c, -1):
        return "A_lower"
    if S.sig(c, +1):
        return "A0_lower"
    return "none"


def analyse():
    prim = S.compare_runs(A0, A, "S3")
    v = verdict(prim)
    aux = {m: S.compare_runs(A0, A, m) for m in AUX}
    llama = S.compare_runs(A0, A, "S3", root=S.REF2, field2="refusal")
    lv = {"S3": dict(A0_G0=S.level(A0, "S3"), A_G0_matched=S.level(A, "S3"), A_G0_5seeds=S.level(A + A_OLD, "S3"),
                     A_G0_old=S.level(["A_G0_s42"] + A_OLD, "S3"))}
    for m in ("BRR_img_req", "BRR_img_nolist", "BRR_img", "BI", "AI"):
        lv[m] = dict(A0_G0=S.level(A0, m), A_G0_matched=S.level(A, m), A_G0_5seeds=S.level(A + A_OLD, m))
    # the same comparison with the order-paired seeds of reform.analysis.supplementary, for reference
    supp = json.load(open(MET / "s12_supp_stats.json"))["S3"]
    return dict(primary=prim, verdict=v, interpretation=TXT[v], aux=aux, llama_S3=dict(cmp=llama, verdict=verdict(llama)),
                levels=lv, arbitrary_pairing_S3=dict(primary={k: supp["primary"][k] for k in ("runs_1", "runs_2", "rate_1", "rate_2", "diff", "ci95_two_stage", "per_seed_diff", "p")},
                                      interpretation=supp["interpretation"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    S.LIMIT = a.limit
    t0 = time.time()
    R = dict(created=time.strftime("%Y-%m-%d %H:%M"), bootstrap=S.B, alpha=S.ALPHA, seeds=SEEDS, runs_A0=A0, runs_A=A, limit=a.limit)
    R.update(analyse())
    c = R["primary"]
    print("verdict", R["verdict"], "rates", c["rate_1"], c["rate_2"], "diff", c["diff"], c["ci95_two_stage"], "per_seed", c["per_seed_diff"], "p", c["p"])
    print("llama", R["llama_S3"]["verdict"], R["llama_S3"]["cmp"]["diff"], "A_G0 5 seeds S3", R["levels"]["S3"]["A_G0_5seeds"]["per_seed"])
    print(f"elapsed {time.time() - t0:.0f}s")
    if a.limit:
        return
    if OUT.exists() and not a.force:
        sys.exit("outputs exist; use --force")
    json.dump(R, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
