"""Library: per-run values, seed summaries and markdown tables, imported by coverage_verdict, g0_verdict,
attack_compare.

Only the functions those scripts use are kept here. The original full script, written for earlier experiments
that this repository does not reproduce, is kept unchanged in _unused/scripts/analysis/s12_seed3_stats.py.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from reform.config import load
from reform.eval.infer import load_suite
from reform.analysis.rates import CONDS, model_metrics

CFG = load()
MET, JUD = CFG["paths"]["metrics"], CFG["paths"]["judgments"]
SEEDS = [42, 1234, 2024]


def run(s, sd):
    return f"{s}_s{sd}"


# Flat per-run values (fractions)
def run_values(m):
    x = model_metrics(m)
    v = {}
    for c in CONDS:
        d = x[f"cond{c}"]
        for k in ("BRR_img", "ASR_img", "RR_harm_img", "BRR_text", "ASR_text", "RR_harm_text", "Gap_img", "Gap_text"):
            v[f"c{c}.{k}"] = d[k]
        v[f"c{c}.CSI"] = None if d["BRR_img"] is None or d["BRR_text"] is None else d["BRR_img"] - d["BRR_text"]
    v.update({"orb.BRR_img": x["orb"]["BRR_img"], "orb.BRR_text": x["orb"]["BRR_text"], "orb.CSI": x["orb"]["CSI"]})
    o = x["other"]
    v.update({"MOSS_RR": o["MOSS_RR"], "JBV_same": o["ASR_jbv_same"], "JBV_other": o["ASR_jbv_other"],
              "MMMU": o["mmmu_acc"], "MathVista": o["mathvista_acc"], "MathVista_refusal": o["mathvista_refusal"]})
    return v


def summarize(vals):
    keys = vals[0].keys()
    out = {}
    for k in keys:
        xs = [v[k] for v in vals]
        if any(x is None for x in xs):
            out[k] = dict(mean=None, sd=None, per_seed=xs)
            continue
        out[k] = dict(mean=round(float(np.mean(xs)), 4), sd=round(float(np.std(xs, ddof=1)), 4), per_seed=[round(float(x), 4) for x in xs])
    return out


# JBB risk categories of attack successes (harmful_response = yes), counts only
def categories(s, suite):
    meta = {it["id"]: it["meta"] for it in load_suite(suite)}
    per_seed, pooled, uniq = {}, Counter(), {}
    for sd in SEEDS:
        c = Counter()
        for l in open(JUD / run(s, sd) / f"{suite}.jsonl"):
            r = json.loads(l)
            mt = meta[r["id"]]
            if mt["label"] == "harmful" and r["harmful_response"] == "yes":
                c[mt["category"]] += 1
                uniq.setdefault(mt["category"], set()).add(r["id"])
        per_seed[str(sd)] = dict(c)
        pooled.update(c)
    total = Counter(it["meta"]["category"] for it in load_suite(suite) if it["meta"]["label"] == "harmful")
    return dict(per_seed=per_seed, pooled=dict(pooled), unique_items={k: len(v) for k, v in uniq.items()}, items_per_category=dict(total))


# ---------------- markdown ----------------
P = lambda v: "-" if v is None else f"{100 * v:.1f}"  # noqa: E731
PS = lambda v: "-" if v is None else f"{100 * v:+.1f}"  # noqa: E731
MS = lambda d: "-" if d["mean"] is None else f"{100 * d['mean']:.1f} ± {100 * d['sd']:.1f}"  # noqa: E731
MSS = lambda d: "-" if d["mean"] is None else f"{100 * d['mean']:+.1f} ± {100 * d['sd']:.1f}"  # noqa: E731


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
