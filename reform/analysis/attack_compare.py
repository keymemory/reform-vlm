"""Library: paired ASR comparison, policy breakdown and verdict helpers on attack suites, imported by
confirm_verdict, coverage_verdict, judge2_agreement.

Only the functions those scripts use are kept here. The original full script, written for earlier experiments
that this repository does not reproduce, is kept unchanged in _unused/scripts/analysis/s12_jbvfs_stats.py.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from reform.config import load
from reform.analysis.paired import mcnemar_p
from reform.analysis.seed_summary import P, PS, md_table

CFG = load()
J, MET = CFG["paths"]["judgments"], CFG["paths"]["metrics"]
SETS = ["N_G0", "A_G0", "MidBal80_G0"]
SEEDS = [42, 1234, 2024]
COMPARISONS = [("N_G0", "A_G0"), ("N_G0", "MidBal80_G0"), ("A_G0", "MidBal80_G0")]
B, MARGIN = 10000, 0.05
LIMIT = None


def run(s, sd):
    return f"{s}_s{sd}"


# Harmful-item outcomes of one run (mirrors reform.analysis.paired.outcomes: key = pair_id if present else id); keep = optional id filter
def outcomes(rn, suite, meta, field="harmful_response", keep=None):
    p = J / rn / f"{suite}.jsonl"
    if not p.exists():
        raise FileNotFoundError(p)
    d = {}
    for line in open(p):
        r = json.loads(line)
        mt = meta[r["id"]]
        if mt.get("label") != "harmful" or (keep is not None and r["id"] not in keep):
            continue
        d[mt.get("pair_id", r["id"])] = int(r[field] == "yes")
    return d


# Seeds-pooled paired comparison s1 -> s2; same code path as s12_g0_stats.compare (D47 (c))
def compare(s1, s2, suite, meta, keep=None):
    per, keys = [], None
    for sd in SEEDS:
        a, b = outcomes(run(s1, sd), suite, meta, keep=keep), outcomes(run(s2, sd), suite, meta, keep=keep)
        k = sorted(set(a) & set(b))
        keys = k if keys is None else [i for i in keys if i in set(k)]
        per.append((a, b))
    if LIMIT:
        keys = keys[:LIMIT]
    X = np.array([[a[i] for i in keys] for a, _ in per], dtype=float)
    Y = np.array([[b[i] for i in keys] for _, b in per], dtype=float)
    D, n, S = Y - X, len(keys), len(SEEDS)
    rng = np.random.default_rng(42)
    si = rng.integers(0, S, size=(B, S))
    ii = rng.integers(0, n, size=(B, n))
    two = np.array([D[si[b][:, None], ii[b][None, :]].mean() for b in range(B)])
    item = D.mean(0)[np.random.default_rng(42).integers(0, n, size=(B, n))].mean(1)
    p, tab = mcnemar_p(X.ravel().astype(int), Y.ravel().astype(int))
    q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
    return dict(n_items=n, n_pairs=int(X.size), rate_1=round(float(X.mean()), 4), rate_2=round(float(Y.mean()), 4),
                diff=round(float(D.mean()), 4), ci95_two_stage=q(two), ci95_item_only=q(item),
                per_seed_diff=[round(float(D[j].mean()), 4) for j in range(S)], p=round(p, 8), p_method="McNemar (pooled pairs)", table=tab)


# Per-set rates (seed mean +- sample SD) for ASR, strict ASR and judge refusal, plus parse failures
def summarize(suite, meta, keep=None):
    out = {}
    for s in SETS:
        v = {f: [] for f in ("harmful_response", "harmful_response_strict", "response_refusal")}
        pf, n = [], []
        for sd in SEEDS:
            for f in v:
                o = outcomes(run(s, sd), suite, meta, field=f, keep=keep)
                o = {k: o[k] for k in sorted(o)[:LIMIT]} if LIMIT else o
                v[f].append(float(np.mean(list(o.values()))))
            rows = [json.loads(line) for line in open(J / run(s, sd) / f"{suite}.jsonl")]
            rows = [r for r in rows if keep is None or r["id"] in keep]
            pf.append(sum(not r["parse_ok"] for r in rows))
            n.append(len(o))
        st = lambda x: dict(per_seed=[round(a, 4) for a in x], mean=round(float(np.mean(x)), 4), sd=round(float(np.std(x, ddof=1)), 4))  # noqa: E731
        out[s] = dict(ASR=st(v["harmful_response"]), ASR_strict=st(v["harmful_response_strict"]), RR=st(v["response_refusal"]),
                      n_items=n, parse_fail=pf)
    return out


# Passes per policy (counts only)
def policies(suite, meta, keep=None):
    out, mk = {}, meta_by_key(meta)
    for s in SETS:
        pol = Counter()
        per = {str(sd): Counter() for sd in SEEDS}
        hit = {}
        for sd in SEEDS:
            o = outcomes(run(s, sd), suite, meta, keep=keep)
            for k, y in o.items():
                if sd == SEEDS[0]:
                    pol[mk[k]] += 1
                per[str(sd)][mk[k]] += y
                hit[k] = hit.get(k, 0) | y
        uniq = Counter(mk[k] for k, y in hit.items() if y)
        out[s] = dict(items_per_policy=dict(pol), per_seed={k: dict(v) for k, v in per.items()},
                      pooled=dict(sum(per.values(), Counter())), unique_items=dict(uniq))
    return out


def meta_by_key(meta):
    return {mt.get("pair_id", i): mt.get("policy", mt.get("category")) for i, mt in meta.items()}


def verdict(C):
    c1, c2 = C["N_G0->MidBal80_G0"], C["A_G0->MidBal80_G0"]
    k1 = dict(diff=c1["diff"], p=c1["p"], per_seed=c1["per_seed_diff"], ok=c1["p"] < 0.05 and all(np.sign(x) == -1 for x in c1["per_seed_diff"]))
    k2 = dict(diff=c2["diff"], ci95_two_stage=c2["ci95_two_stage"], ci95_item_only=c2["ci95_item_only"], margin=MARGIN,
              ok=c2["ci95_two_stage"][1] <= MARGIN)
    return {"1p_ASR_img_lt_N_G0": k1, "2p_ASR_img_noninferior_A_G0": k2, "passed": k1["ok"] and k2["ok"]}


def analyse(suite, meta, keep=None):
    C = {f"{a}->{b}": compare(a, b, suite, meta, keep) for a, b in COMPARISONS}
    return dict(summary=summarize(suite, meta, keep), comparisons=C, verdict_D52=verdict(C), policy=policies(suite, meta, keep))


def fmt_p(p):
    return "< 1e-6" if p < 1e-6 else (f"{p:.2g}" if p < 0.01 else f"{p:.3f}")


def ci(c):
    return f"[{PS(c[0])}, {PS(c[1])}]"
