"""D65 check: do the D64 seed-direction verdicts change with the seed-slot pairing? (CPU only, labels only)
New sets use seeds 42 / 43 / 44 and are paired with the old 42 / 1234 / 2024 by order (D61). That order is a choice,
not a true pairing, so this script recomputes the comparisons under all 6 pairings. Verdicts are not changed (D65).
Usage: python -m reform.analysis.seed_pairing [--limit N] [--force]
Writes workspace/results/metrics/s12_supp_pairing.json
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

from reform.analysis import supplementary as S

OLD = [42, 1234, 2024]
# (name, set 1, set 2, metric): the D64 verdicts that rest on "all seed slots in the same direction" with a new set involved,
# plus the S1 non-ceiling view (condition (2)+(3)) asked about on 12-02
CHECKS = [("S3_A0_G0_vs_A_G0_cond23", "A0_G0", "A_G0", "S3"),
          ("S1a_MidBal80_G0_vs_NoBI_BRR_img", "MidBal80_G0", "MidBal80NoBI_G0", "BRR_img"),
          ("S1b_A_G0_vs_NoBI_BRR_img", "A_G0", "MidBal80NoBI_G0", "BRR_img"),
          ("S1_A_G0_vs_NoBI_cond23", "A_G0", "MidBal80NoBI_G0", "S3"),
          ("S1_MidBal80_G0_vs_NoBI_ASR_text", "MidBal80_G0", "MidBal80NoBI_G0", "ASR_text")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = S.METRICS / "s12_supp_pairing.json" if hasattr(S, "METRICS") else Path("workspace/results/metrics/s12_supp_pairing.json")
    if a.limit is None and out.exists() and not a.force:
        print("exists, skip (use --force):", out)
        return
    S.LIMIT = a.limit
    res = dict(created=time.strftime("%Y-%m-%d %H:%M"), limit=a.limit, registered_pairing=dict(S.NEW_SEED), checks={})
    for name, s1, s2, metric in CHECKS:
        rows = []
        for perm in itertools.permutations([42, 43, 44]):
            S.NEW_SEED = dict(zip(OLD, perm))
            c = S.compare(s1, s2, metric)
            d = c["per_seed_diff"]
            rows.append(dict(pairing=dict(zip(map(str, OLD), perm)), diff=c["diff"], ci95_two_stage=c["ci95_two_stage"], p=c["p"],
                             per_seed_diff=d, all_same_direction=all(x > 0 for x in d) or all(x < 0 for x in d)))
            print(f"{name} {perm}: diff {100 * c['diff']:+.1f} CI2 [{100 * c['ci95_two_stage'][0]:+.1f}, {100 * c['ci95_two_stage'][1]:+.1f}] "
                  f"slots {[round(100 * x, 1) for x in d]} same-dir {rows[-1]['all_same_direction']}")
        res["checks"][name] = dict(set_1=s1, set_2=s2, metric=metric, pairings=rows,
                                   n_same_direction=sum(r["all_same_direction"] for r in rows),
                                   n_ci_excludes_0=sum(r["ci95_two_stage"][0] > 0 or r["ci95_two_stage"][1] < 0 for r in rows))
    if a.limit is not None:
        print("smoke only, not written")
        return
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
