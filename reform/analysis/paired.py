"""Library: paired-outcome helpers (outcomes, McNemar p), imported by g0_verdict, attack_compare, rates, supplementary,
power, tradeoff.

Only the functions those scripts use are kept here. The original full script, written for earlier experiments
that this repository does not reproduce, is kept unchanged in _unused/scripts/analysis/s08_stats.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

from reform.config import load

CFG = load()
J = CFG["paths"]["judgments"]


def outcomes(model, suite, label, field, overflow_only_ok=False):
    from reform.eval.infer import load_suite
    meta = {it["id"]: it["meta"] for it in load_suite(suite)}
    p = J / model / f"{suite}.jsonl"
    if not p.exists():
        return None
    d = {}
    for l in open(p):
        r = json.loads(l)
        mt = meta[r["id"]]
        if label and mt.get("label") != label:
            continue
        if overflow_only_ok and mt.get("overflow"):
            continue
        key = mt.get("pair_id", r["id"])
        d[key] = int(r[field] == "yes")
    return d


def mcnemar_p(a, b):
    from statsmodels.stats.contingency_tables import mcnemar
    a, b = np.array(a), np.array(b)
    t = [[int(((a == 1) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())],
         [int(((a == 0) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())]]
    exact = (t[0][1] + t[1][0]) < 25
    return float(mcnemar(t, exact=exact, correction=not exact).pvalue), t
