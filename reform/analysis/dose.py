"""Attack-data amount curves: the REFORM set MidBal80_G0 against attack-only Dose-k sets, using the comparison code of
reform.analysis.supplementary.
small: k = 0, 5, 10, 25, 75, 200 and 499 attack images (seven doses); also stores the refusal-format word counts.
mid: k = 0, 5, 10, 15, 20, 25, 75, 200 and 499 (nine doses); also stores the seven-dose verdict from s12_dose_small_stats.json,
so small runs first.
Each part gives one combined verdict (ii, i+, i0, iii), auxiliary families, the verdict under all six seed pairings and a
linear interpolation. Writes workspace/results/metrics/s12_dose_small_stats.json and s12_dose_mid_stats.json.
Usage: python -m reform.analysis.dose [--what small|mid|both] [--limit N] [--force]   (--limit: first N items per suite, print only)
"""
import argparse
import itertools
import json
import time

import numpy as np

from reform.analysis import supplementary as S

SMALL = ["Adose5_G0", "Adose10_G0"]
MID = ["Adose15_G0", "Adose20_G0"]
# Dose-k sets trained with seeds 42 / 43 / 44 (paired by order with the seed slots); a set name that a curve does not use has no effect
S.NEW_SETS = set(S.NEW_SETS) | set(SMALL) | set(MID)
DOSE7 = [("N_G0", 0), ("Adose5_G0", 5), ("Adose10_G0", 10), ("Adose25_G0", 25), ("Adose75_G0", 75), ("Adose200_G0", 200), ("A_G0", 499)]
DOSE9 = [("N_G0", 0), ("Adose5_G0", 5), ("Adose10_G0", 10), ("Adose15_G0", 15), ("Adose20_G0", 20), ("Adose25_G0", 25), ("Adose75_G0", 75),
         ("Adose200_G0", 200), ("A_G0", 499)]
OTHER_SETS = ["MidBal80_G0", "MidBal80Cov_G0", "MidBal80NoBI_G0", "A0_G0"]
TARGET = "MidBal80_G0"   # the REFORM set compared against the dose curve
# out: output file; doses: the curve; show: doses whose relations are stored for each seed pairing
PARTS = {"small": dict(out=S.MET / "s12_dose_small_stats.json", doses=DOSE7, show=SMALL),
         "mid": dict(out=S.MET / "s12_dose_mid_stats.json", doses=DOSE9, show=MID + ["Adose25_G0"])}

TXT = {"ii": "Reducing only the amount of attack data reaches a balance at least as good as REFORM. No benefit of the benign pairs was seen.",
       "i+": "Dose models with the same or weaker attack defense than REFORM still have higher benign image refusal. "
             "Reducing only the amount of attack data does not reach the balance of REFORM (checked directly at the same level).",
       "i0": "No dose beats REFORM by reducing only the amount of attack data. However, no dose model has the same attack level "
             "as REFORM, so a direct comparison at the same level was not possible.",
       "iii": "No difference between tuning the amount of attack data and REFORM could be established."}


# Relation of the second set to the first: H(igher), L(ower) or S(ame) under the significance rule
def rel(c):
    return "H" if S.sig(c, +1) else ("L" if S.sig(c, -1) else "S")


# Combined verdict over a dose list (first matching rule: ii, i+, i0, iii)
def family(doses, target=TARGET, bi="BI", ai="AI", root_bi=S.QWEN):
    rows = []
    for d, k in doses:
        c_bi, c_ai = S.compare(target, d, bi, root_bi), S.compare(target, d, ai)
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
    return dict(target=target, bi=bi, ai=ai, judge_bi="qwen3guard" if root_bi == S.QWEN else "refusal2", rows=rows,
                dominating=dom, iplus=iplus, eligible=[r["dose"] for r in elig], verdict=v, interpretation=TXT[v])


# Levels of every curve set and the other G0 sets
def summaries(doses):
    out = {}
    for s in [d for d, _ in doses] + OTHER_SETS:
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


# BI on the dose curve at the AI of REFORM, by straight lines between neighbouring doses (descriptive only)
def interpolate(SUM, doses):
    ai_o = SUM[TARGET]["AI"]["mean"]
    pts = [(d, k, SUM[d]["AI"]["mean"], SUM[d]["BI"]["mean"]) for d, k in doses]
    for (d1, k1, a1, b1), (d2, k2, a2, b2) in zip(pts, pts[1:]):
        if min(a1, a2) <= ai_o <= max(a1, a2) and a1 != a2:
            return dict(target_AI=ai_o, target_BI=SUM[TARGET]["BI"]["mean"], between=[d1, d2], k=[k1, k2],
                        BI_at_target_AI=round(b1 + (ai_o - a1) * (b2 - b1) / (a2 - a1), 4))
    return dict(target_AI=ai_o, target_BI=SUM[TARGET]["BI"]["mean"], between=None, note="REFORM AI outside the curve's AI range")


# The verdict under all 6 pairings of new seeds 42 / 43 / 44 to old slots 42 / 1234 / 2024 (the default order is one choice)
def pairing(doses, show):
    keep, res = dict(S.NEW_SEED), []
    for perm in itertools.permutations([42, 43, 44]):
        S.NEW_SEED = dict(zip(S.SLOTS, perm))
        f = family(doses)
        res.append(dict(pairing={str(k): v for k, v in S.NEW_SEED.items()}, verdict=f["verdict"], iplus=f["iplus"], dominating=f["dominating"],
                        small={r["dose"]: dict(bi_rel=r["bi_rel"], ai_rel=r["ai_rel"], cls=r["cls"]) for r in f["rows"] if r["dose"] in show}))
    S.NEW_SEED = keep
    return res


# One curve: compute, print and write its JSON (not with --limit; an existing file is kept unless --force)
def run_part(name, limit, force):
    P = PARTS[name]
    out, doses = P["out"], P["doses"]
    if not limit and out.exists() and not force:
        print("exists, skip (use --force):", out.relative_to(S.ROOT))
        return
    t0 = time.time()
    R = dict(created=time.strftime("%Y-%m-%d %H:%M"), limit=limit, seed_slots=S.SLOTS, new_seed=S.NEW_SEED)
    R["summary"] = summaries(doses)
    R["main"] = family(doses)
    R["cov"] = family(doses, target="MidBal80Cov_G0")
    R["eval3"] = family(doses, bi="BRR_img", ai="ASR_img")
    R["llama_bi"] = family(doses, root_bi=S.REF2)
    R["pairing"] = pairing(doses, P["show"])
    R["interpolation"] = interpolate(R["summary"], doses)
    if name == "small":
        # refusal-format word counts of the training sets, stored for reference when available
        fcp = S.MET / "s12_refusal_format_count.json"
        R["format_count"] = json.load(open(fcp)) if fcp.exists() else None
    else:
        # seven-dose verdict of the small curve, stored for reference
        small_p = PARTS["small"]["out"]
        R["small_dose_verdict"] = {k: json.load(open(small_p))["main"][k] for k in ("verdict", "interpretation")} if small_p.exists() else None
    print(name, "verdict", R["main"]["verdict"], "iplus", R["main"]["iplus"], "dom", R["main"]["dominating"])
    for r in R["main"]["rows"]:
        print(f"  {r['dose']:12s} k={r['k']:3d} BI {S.P(r['BI']['rate_2'])} AI {S.P(r['AI']['rate_2'])} ai {r['ai_rel']} bi {r['bi_rel']} {r['cls']}")
    print("aux", {k: R[k]["verdict"] for k in ("cov", "eval3", "llama_bi")}, "pairing", [p["verdict"] for p in R["pairing"]])
    print("interp", R["interpolation"])
    print(f"elapsed {time.time() - t0:.0f}s")
    if limit:
        return
    json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
    print("wrote", out.relative_to(S.ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["small", "mid", "both"], default="both")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    S.LIMIT = a.limit
    for name in (["small", "mid"] if a.what == "both" else [a.what]):
        run_part(name, a.limit, a.force)


if __name__ == "__main__":
    main()
