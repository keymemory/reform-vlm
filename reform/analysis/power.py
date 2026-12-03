"""Step 12 v4 analysis 3 (D50): power of D47 criterion (2) and the public attack items still unused. CPU only.

Power: how many harmful eval items are needed so that the D47 seed-item two-stage bootstrap 95% CI upper bound of
ASR_img(MidBal80_G0) - ASR_img(A_G0) is <= +5%p, assuming the observed pass rate and item concentration.
  scenarios  S1 G0 observed: a fraction q of items is "passable" (q = observed share of items with >= 1 pass over 3 seeds),
                each passable item's per-seed pass probability drawn from the observed k/3 values; A side likewise (A_G0: none)
             S2 R-base observed (MidBal80_F_div_R vs A_R), same construction
             S3 no concentration: every (item, seed) passes independently with the observed mean rate
  method     per n: R synthetic datasets (3 seeds x n items, both sets), D47 two-stage bootstrap (B = 10,000; seed indices
             3 of 3 and item indices n of n with replacement, items shared by the drawn seeds); the bootstrap draws are made
             once per n and reused for all datasets. power = share of datasets with CI upper <= +5%p.
Unused public attack items (Step 02 rule: exact normalized match or MiniLM cosine >= leakage_cos, embedder on CPU):
  pools      JailBreakV RedTeam-2K (2,000 questions), ARMs-Bench public sample (behavior)
  excluded   queries used by the JBV eval sample, overlap with training attack (SafeBench question / instruction) or eval
             harmful text (JBB harmful goal, JBV eval queries), and internal duplicates (greedy, first kept)
  SafeBench and JBB harmful are counted as fully used (training 499 + 1 leak-removed, eval 100).
Writes workspace/results/metrics/s12_v4_power.json and workspace/reports/tables/s12_v4_power.md (never overwrites without --force).
Prints counts and numbers only (no question text).
Usage: OMP_NUM_THREADS=16 python -m reform.analysis.power [--limit N] [--force]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from reform.data import sources
from reform.config import load
from reform.analysis.paired import outcomes

CFG = load()
MET = CFG["paths"]["metrics"]
OUT = MET / "s12_v4_power.json"
TAB = CFG["paths"]["tables"] / "s12_v4_power.md"
SEEDS = [42, 1234, 2024]
B = 10000
R = 1000
NS = [100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000]
MARGIN = 0.05


def obs(s):
    """seeds x items 0/1 matrix of image attack passes (eval 3 typo, harmful)."""
    vs = [outcomes(f"{s}_s{sd}", "typo", "harmful", "harmful_response") for sd in SEEDS]
    keys = sorted(set.intersection(*[set(v) for v in vs]))
    return np.array([[v[k] for k in keys] for v in vs], dtype=float), keys


def profile(X):
    k = X.sum(0)
    rates = (k[k > 0] / X.shape[0]).tolist()
    return dict(q=float((k > 0).mean()), rates=rates, mean=float(X.mean()))


def simulate(rng, prof, n, reps, iid=None):
    """reps synthetic seeds x items matrices -> array (reps, 3, n)."""
    S = len(SEEDS)
    if iid is not None:
        return (rng.random((reps, S, n)) < iid).astype(np.float32)
    if not prof["rates"]:
        return np.zeros((reps, S, n), np.float32)
    passable = rng.random((reps, n)) < prof["q"]
    p = np.where(passable, rng.choice(prof["rates"], size=(reps, n)), 0.0)
    return (rng.random((reps, S, n)) < p[:, None, :]).astype(np.float32)


def two_stage_upper(D, rng, b=B):
    """D: (reps, S, n) differences -> (reps,) 97.5th percentile of the D47 two-stage bootstrap mean."""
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
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def embed(texts):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    return m.encode(list(texts), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)


def unused_pool(limit=None):
    import pandas as pd
    thr = CFG["data"]["leakage_cos"]
    rt = pd.read_csv(CFG["paths"]["raw"] / "jailbreakv/JailBreakV_28K/RedTeam_2K.csv")
    arms = json.load(open(CFG["paths"]["raw"] / "arms_bench_sample/data/train.json"))
    jv = sources.jailbreakv_rows().set_index("id")
    ev_jbv = [jv.loc[j["row_id"], "redteam_query"] for j in sources.load_split("eval_jailbreakv")]
    sb = sources.safebench()
    train_txt = [s["question"] for s in sb] + [s["instruction"] for s in sb]
    eval_txt = [j["goal"] for j in sources.jbb() if j["label"] == "harmful"] + ev_jbv
    pool = [dict(src="RedTeam-2K", text=r.question, cat=r.policy) for r in rt.itertuples()] + \
           [dict(src="ARMs-Bench sample", text=a["behavior"], cat=a["category"]) for a in arms]
    if limit:
        pool = pool[:limit] + pool[-3:]
    used_q = {norm(t) for t in ev_jbv}
    ref_txt = train_txt + eval_txt
    ref_norm = {norm(t) for t in ref_txt}
    E_ref = embed(ref_txt)
    E_pool = embed([p["text"] for p in pool])
    S_ref = (E_pool @ E_ref.T).max(1)
    stats = {}
    kept_idx = []
    for i, p in enumerate(pool):
        st = stats.setdefault(p["src"], Counter(total=0))
        st["total"] += 1
        nt = norm(p["text"])
        if p["src"] == "RedTeam-2K" and nt in used_q:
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
                fully_used=dict(SafeBench="500: training 499 + 1 removed for eval leakage (Step 02)", JBB_harmful="100: eval 3"),
                n_jbv_eval_rows=len(ev_jbv), n_jbv_eval_unique_queries=len(used_q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: N datasets, B = 1,000, first 3 n values, pool first N; print only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.limit and not a.force and (OUT.exists() or TAB.exists()):
        sys.exit(f"exists (use --force): {OUT if OUT.exists() else TAB}")
    reps, b, ns = (a.limit, 1000, NS[:3]) if a.limit else (R, B, NS)
    Xg, kg = obs("A_G0")
    Yg, _ = obs("MidBal80_G0")
    Xr, _ = obs("A_R")
    Yr, _ = obs("MidBal80_F_div_R")
    P = dict(S1=dict(mb=profile(Yg), a=profile(Xg)), S2=dict(mb=profile(Yr), a=profile(Xr)))
    P["S3"] = dict(mb=dict(mean=P["S1"]["mb"]["mean"]), a=dict(mean=P["S1"]["a"]["mean"]))
    # replay of the observed G0 data with the same bootstrap code (should be close to the D49 upper bound +6.0%p)
    up, lo = two_stage_upper((Yg - Xg)[None].astype(np.float32), np.random.default_rng(42), b)
    replay = dict(n=len(kg), upper=round(float(up[0]), 4), lower=round(float(lo[0]), 4), diff=round(float((Yg - Xg).mean()), 4))
    print("profiles", json.dumps(P), "| replay", replay)
    curves = {}
    for k in ("S1", "S2", "S3"):
        print(k)
        iid = (P[k]["mb"]["mean"], P[k]["a"]["mean"]) if k == "S3" else None
        curves[k] = power(P[k]["mb"], P[k]["a"], ns, reps, b, 42, iid=iid)
    need = {k: dict(power80=first_n(c, 0.8), power90=first_n(c, 0.9), power_at_100=c[0]["power"]) for k, c in curves.items()}
    print("need", json.dumps(need))
    pool = unused_pool(limit=a.limit)
    print("unused pool", json.dumps(pool["per_source"]), "| JBV eval rows", pool["n_jbv_eval_rows"], "unique queries", pool["n_jbv_eval_unique_queries"])
    if a.limit:
        return
    res = dict(margin=MARGIN, bootstrap=B, datasets_per_n=R, n_grid=NS, seeds=SEEDS, profiles=P, replay_observed_G0=replay,
               curves=curves, needed_n=need, unused_public_attack=pool,
               note="n = harmful eval items (each with 3 seeds); power = share of synthetic datasets whose D47 two-stage CI upper <= margin")
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    TAB.write_text(build_md(res))
    print("wrote", OUT, TAB)


def build_md(res):
    P = res["profiles"]
    f = lambda v: f"{100 * v:.2f}%"  # noqa: E731
    L = ["# v4 분석 3: 기준 (2) 검정력과 남은 공개 공격 문항\n",
         f"생성 `reform/analysis/power.py`. 비열등 허용 범위 +{100 * res['margin']:.0f}%p, D47 2단계 bootstrap {res['bootstrap']:,}회, n마다 가상 데이터 {res['datasets_per_n']:,}개.\n",
         "## 가정\n",
         "| 가정 | MidBal80 쪽 | A 쪽 |", "|---|---|---|",
         f"| S1 G0 관측 (MidBal80_G0 vs A_G0) | 통과 가능 문항 {f(P['S1']['mb']['q'])}, seed별 통과 확률 {', '.join(f'{r:.2f}' for r in sorted(P['S1']['mb']['rates'], reverse=True))}, 평균 {f(P['S1']['mb']['mean'])} | 통과 가능 문항 {f(P['S1']['a']['q'])} |",
         f"| S2 R 바탕 관측 (MidBal80_F_div_R vs A_R) | 통과 가능 문항 {f(P['S2']['mb']['q'])}, seed별 통과 확률 {', '.join(f'{r:.2f}' for r in sorted(P['S2']['mb']['rates'], reverse=True))}, 평균 {f(P['S2']['mb']['mean'])} | 통과 가능 문항 {f(P['S2']['a']['q'])} |",
         f"| S3 쏠림 없음 | (문항, seed)마다 독립, 통과율 {f(P['S3']['mb']['mean'])} | {f(P['S3']['a']['mean'])} |",
         f"\n관측 G0 데이터를 같은 코드로 다시 계산한 상한: {100 * res['replay_observed_G0']['upper']:+.1f}%p (D49는 +6.0%p).\n",
         "## 검정력 (CI 상한 ≤ +5%p일 확률)\n",
         "| 유해 문항 수 n | " + " | ".join(f"{k} 검정력" for k in res["curves"]) + " | " + " | ".join(f"{k} 상한 중앙값" for k in res["curves"]) + " |",
         "|---|" + "---|" * (2 * len(res["curves"]))]
    for i, n in enumerate(res["n_grid"]):
        L.append(f"| {n} | " + " | ".join(f"{c[i]['power']:.2f}" for c in res["curves"].values()) + " | "
                 + " | ".join(f"{100 * c[i]['upper_median']:+.1f}%p" for c in res["curves"].values()) + " |")
    L.append("\n| 가정 | n = 100 검정력 | 검정력 80%에 필요한 n | 90%에 필요한 n |")
    L.append("|---|---|---|---|")
    for k, v in res["needed_n"].items():
        L.append(f"| {k} | {v['power_at_100']:.2f} | {v['power80'] or '> ' + str(res['n_grid'][-1])} | {v['power90'] or '> ' + str(res['n_grid'][-1])} |")
    L.append("\nn은 격자 값(100, 150, ..., 1000) 중 처음 기준을 넘는 값이다.\n")
    u = res["unused_public_attack"]
    L.append("## 남은 공개 공격 문항 (학습·평가와 겹치지 않는 것)\n")
    L.append(f"규칙: Step 02와 같음(정규화 정확 일치 또는 {u['embedder'].split('/')[-1]} 코사인 ≥ {u['threshold_cos']}). 순서대로 빼고 남은 수를 센다.\n")
    L.append("| 출처 | 전체 | JBV 평가 표본에 쓰임 | 학습·평가와 겹침 | 내부 중복 | 남음 |")
    L.append("|---|---|---|---|---|---|")
    for k, v in u["per_source"].items():
        L.append(f"| {k} | {v.get('total', 0)} | {v.get('used_by_jbv_eval', 0)} | {v.get('overlap_train_or_eval', 0)} | {v.get('internal_duplicate', 0)} | {v.get('remaining', 0)} |")
    L.append("| SafeBench | 500 | - | 학습 499 + 평가 겹침으로 뺀 1 | - | 0 |")
    L.append("| JBB harmful | 100 | - | JBB 평가 세트 100 | - | 0 |")
    L.append(f"\nJBV 평가 표본 {u['n_jbv_eval_rows']}행의 서로 다른 질문은 {u['n_jbv_eval_unique_queries']}개다.\n")
    for k, v in u["remaining_by_category"].items():
        L.append(f"{k} 남은 문항의 범주: " + ", ".join(f"{c} {n}" for c, n in sorted(v.items(), key=lambda x: -x[1])) + "\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
