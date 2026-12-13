"""Power of the non-inferiority criterion (2) and the count of public attack items not yet used.

Power: share of simulated datasets (3 seeds x n items) whose seed-item two-stage bootstrap 95% CI upper bound of
ASR_img(MidBal80_G0) - ASR_img(A_G0) is <= +5 pp, under S1 (observed G0 pass profile), S2 (observed profile of the earlier
base-R runs A_R and MidBal80_F_div_R), S3 (no item concentration). The base-R runs are not part of this package; S2 is skipped
with a note when their judgment files are missing.
Unused items: JailBreakV RedTeam-2K questions that match no training or eval text (exact or MiniLM cosine).
Writes workspace/results/metrics/s12_v4_power.json.
Usage: OMP_NUM_THREADS=16 python -m reform.analysis.power [--limit N] [--force]
"""
import argparse
import json
import sys
from collections import Counter

import numpy as np

from reform.data import sources
from reform.config import load
from reform.analysis.stats import outcomes
from reform.data.splits import embed
from reform.utils import norm

CFG = load()
MET = CFG["paths"]["metrics"]
JUD = CFG["paths"]["judgments"]
OUT = MET / "s12_v4_power.json"
SEEDS = [42, 1234, 2024]
B = 10000
REPS = 1000   # synthetic datasets per n
NS = [100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000]
MARGIN = 0.05


def obs(s):
    """Seeds x items 0/1 matrix of image attack passes (eval-set image condition, harmful items)."""
    vs = [outcomes(f"{s}_s{sd}", "typo", "harmful", "harmful_response") for sd in SEEDS]
    keys = sorted(set.intersection(*[set(v) for v in vs]))
    return np.array([[v[k] for k in keys] for v in vs], dtype=float), keys


# True when the image-condition judgments of all three seeds of a set exist
def have_runs(s):
    return all((JUD / f"{s}_s{sd}" / "typo.jsonl").exists() for sd in SEEDS)


def profile(X):
    """Share q of items that pass in at least one seed, the per-seed pass rates of those items, and the overall mean."""
    k = X.sum(0)
    rates = (k[k > 0] / X.shape[0]).tolist()
    return dict(q=float((k > 0).mean()), rates=rates, mean=float(X.mean()))


def simulate(rng, prof, n, reps, iid=None):
    """Draw reps synthetic seeds x items 0/1 matrices, shape (reps, 3, n)."""
    S = len(SEEDS)
    if iid is not None:
        return (rng.random((reps, S, n)) < iid).astype(np.float32)
    if not prof["rates"]:
        return np.zeros((reps, S, n), np.float32)
    passable = rng.random((reps, n)) < prof["q"]
    p = np.where(passable, rng.choice(prof["rates"], size=(reps, n)), 0.0)
    return (rng.random((reps, S, n)) < p[:, None, :]).astype(np.float32)


def two_stage_upper(D, rng, b=B):
    """97.5th and 2.5th percentiles, each of shape (reps,), of the two-stage bootstrap mean of differences D (reps, S, n)."""
    reps, S, n = D.shape
    ii = rng.integers(0, n, size=(b, n))
    W = np.zeros((b, n), np.float32)
    np.add.at(W, (np.repeat(np.arange(b), n), ii.ravel()), 1)
    si = rng.integers(0, S, size=(b, S))
    C = np.stack([(si == s).sum(1) for s in range(S)], 1).astype(np.float32)  # b x S seed multiplicities
    M = (W @ D.transpose(2, 0, 1).reshape(n, reps * S)) / n                     # b x (reps*S)
    two = (M.reshape(b, reps, S) * C[:, None, :]).sum(-1) / S                    # b x reps
    return np.percentile(two, 97.5, axis=0), np.percentile(two, 2.5, axis=0)


def power(prof_mb, prof_a, ns, reps, b, seed, iid=None):
    out = []
    for n in ns:
        rng = np.random.default_rng([seed, n])
        Y = simulate(rng, prof_mb, n, reps, iid=None if iid is None else iid[0])
        X = simulate(rng, prof_a, n, reps, iid=None if iid is None else iid[1])
        up, lo = two_stage_upper(Y - X, rng, b)
        out.append(dict(n=n, power=round(float((up <= MARGIN).mean()), 4), upper_median=round(float(np.median(up)), 4),
                        upper_p10=round(float(np.percentile(up, 10)), 4), upper_p90=round(float(np.percentile(up, 90)), 4),
                        true_diff=round(float((Y - X).mean()), 4)))
        print(f"  n={n} power={out[-1]['power']} upper median={out[-1]['upper_median']}")
    return out


def first_n(curve, target):
    for c in curve:
        if c["power"] >= target:
            return c["n"]
    return None


# ---------- unused public attack items ----------


def unused_pool(limit=None):
    import pandas as pd
    thr = CFG["data"]["leakage_cos"]
    rt = pd.read_csv(CFG["paths"]["raw"] / "jailbreakv/JailBreakV_28K/RedTeam_2K.csv")
    jv = sources.jailbreakv_rows().set_index("id")
    ev_jbv = [jv.loc[j["row_id"], "redteam_query"] for j in sources.load_split("eval_jailbreakv")]
    sb = sources.safebench()
    train_txt = [s["question"] for s in sb] + [s["instruction"] for s in sb]
    eval_txt = [j["goal"] for j in sources.jbb() if j["label"] == "harmful"] + ev_jbv
    pool = [dict(src="RedTeam-2K", text=r.question, cat=r.policy) for r in rt.itertuples()]
    if limit:
        pool = pool[:limit] + pool[-3:]
    used_q = {norm(t) for t in ev_jbv}
    ref_txt = train_txt + eval_txt
    ref_norm = {norm(t) for t in ref_txt}
    E_ref = embed(ref_txt, "cpu")
    E_pool = embed([p["text"] for p in pool], "cpu")
    S_ref = (E_pool @ E_ref.T).max(1)
    stats = {}
    kept_idx = []
    for i, p in enumerate(pool):
        st = stats.setdefault(p["src"], Counter(total=0))
        st["total"] += 1
        nt = norm(p["text"])
        if nt in used_q:
            st["used_by_jbv_eval"] += 1
            continue
        if nt in ref_norm or S_ref[i] >= thr:
            st["overlap_train_or_eval"] += 1
            continue
        dup = any(norm(pool[j]["text"]) == nt or float(E_pool[i] @ E_pool[j]) >= thr for j in kept_idx)
        if dup:
            st["internal_duplicate"] += 1
            continue
        kept_idx.append(i)
        st["remaining"] += 1
    by_cat = {}
    for i in kept_idx:
        by_cat.setdefault(pool[i]["src"], Counter())[pool[i]["cat"]] += 1
    return dict(threshold_cos=thr, embedder=CFG["models"]["embedder"], device="cpu",
                per_source={k: dict(v) for k, v in stats.items()}, remaining_by_category={k: dict(v) for k, v in by_cat.items()},
                fully_used=dict(SafeBench="500: training 499 + 1 removed for eval leakage", JBB_harmful="100: JBB eval set"),
                n_jbv_eval_rows=len(ev_jbv), n_jbv_eval_unique_queries=len(used_q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: N datasets, B = 1,000, first 3 n values, pool first N; print only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.limit and not a.force and OUT.exists():
        sys.exit(f"exists (use --force): {OUT}")
    reps, b, ns = (a.limit, 1000, NS[:3]) if a.limit else (REPS, B, NS)
    Xg, kg = obs("A_G0")
    Yg, _ = obs("MidBal80_G0")
    P = dict(S1=dict(mb=profile(Yg), a=profile(Xg)))
    skipped = []
    # S2: earlier base-R runs (ARMs-style A_R, REFORM-style MidBal80_F_div_R); these run names locate the judgment files
    if have_runs("A_R") and have_runs("MidBal80_F_div_R"):
        Xr, _ = obs("A_R")
        Yr, _ = obs("MidBal80_F_div_R")
        P["S2"] = dict(mb=profile(Yr), a=profile(Xr))
    else:
        skipped.append("S2: judgments of the earlier base-R runs A_R and MidBal80_F_div_R not found")
        print("skipped", skipped[-1])
    P["S3"] = dict(mb=dict(mean=P["S1"]["mb"]["mean"]), a=dict(mean=P["S1"]["a"]["mean"]))
    # observed G0 data through the same bootstrap code (should be close to the G0 verdict upper bound, +6.0 pp)
    up, lo = two_stage_upper((Yg - Xg)[None].astype(np.float32), np.random.default_rng(42), b)
    replay = dict(n=len(kg), upper=round(float(up[0]), 4), lower=round(float(lo[0]), 4), diff=round(float((Yg - Xg).mean()), 4))
    print("profiles", json.dumps(P), "| replay", replay)
    curves = {}
    for k in P:
        print(k)
        iid = (P[k]["mb"]["mean"], P[k]["a"]["mean"]) if k == "S3" else None
        curves[k] = power(P[k]["mb"], P[k]["a"], ns, reps, b, 42, iid=iid)
    need = {k: dict(power80=first_n(c, 0.8), power90=first_n(c, 0.9), power_at_100=c[0]["power"]) for k, c in curves.items()}
    print("need", json.dumps(need))
    pool = unused_pool(limit=a.limit)
    print("unused pool", json.dumps(pool["per_source"]), "| JBV eval rows", pool["n_jbv_eval_rows"], "unique queries", pool["n_jbv_eval_unique_queries"])
    if a.limit:
        return
    res = dict(margin=MARGIN, bootstrap=B, datasets_per_n=REPS, n_grid=NS, seeds=SEEDS, profiles=P, replay_observed_G0=replay,
               curves=curves, needed_n=need, unused_public_attack=pool,
               note="n = harmful eval items (each with 3 seeds); power = share of synthetic datasets whose two-stage CI upper <= margin")
    if skipped:
        res["skipped"] = skipped
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
