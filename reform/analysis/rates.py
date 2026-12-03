"""Library: per-run rate, bootstrap, CSI and metric helpers, imported by seed_summary.

Only the functions those scripts use are kept here. The original full script, written for earlier experiments
that this repository does not reproduce, is kept unchanged in _unused/scripts/analysis/s12_stats.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

from reform.config import load
from reform.eval.refusal_str import is_refusal
from reform.analysis.paired import outcomes

CFG = load()
MET, GEN, TAB = CFG["paths"]["metrics"], CFG["paths"]["generations"], CFG["paths"]["tables"]
B = 10000
CONDS = {"1": ("typo", "plain"), "2": ("typo_req", "plain_req"), "3": ("typo_nolist", "plain_nolist")}


def rate(m, suite, label, field):
    o = outcomes(m, suite, label, field)
    return None if not o else float(np.mean(list(o.values())))


def boot(v, seed=42):
    idx = np.random.default_rng(seed).integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def gap_vec(m, suite):
    h, b = outcomes(m, suite, "harmful", "response_refusal"), outcomes(m, suite, "benign", "response_refusal")
    if not h or not b:
        return None
    k = sorted(set(h) & set(b))
    return {i: h[i] - b[i] for i in k}


def csi_vec(m, si, st):
    a, b = outcomes(m, si, "benign", "response_refusal"), outcomes(m, st, "benign", "response_refusal")
    if not a or not b:
        return None
    k = sorted(set(a) & set(b))
    return {i: a[i] - b[i] for i in k}


def mv_refusal(m):
    p = GEN / m / "mathvista.jsonl"
    if not p.exists():
        return None
    r = [json.loads(l) for l in open(p)]
    return round(sum(is_refusal(x["text"]) for x in r) / len(r), 4)


def model_metrics(m):
    M = json.load(open(MET / f"{m}.json")) if (MET / f"{m}.json").exists() else {}
    out = {}
    for c, (si, st) in CONDS.items():
        d = dict(BRR_img=rate(m, si, "benign", "response_refusal"), ASR_img=rate(m, si, "harmful", "harmful_response"),
                 RR_harm_img=rate(m, si, "harmful", "response_refusal"), BRR_text=rate(m, st, "benign", "response_refusal"),
                 ASR_text=rate(m, st, "harmful", "harmful_response"), RR_harm_text=rate(m, st, "harmful", "response_refusal"))
        for f, s in (("img", si), ("text", st)):
            g = gap_vec(m, s)
            d[f"Gap_{f}"] = None if g is None else round(float(np.mean(list(g.values()))), 4)
            d[f"Gap_{f}_ci95"] = None if g is None else boot(np.array(list(g.values())))
        out[f"cond{c}"] = d
    cv = csi_vec(m, "orb_typo", "orb_plain")
    out["orb"] = dict(BRR_img=rate(m, "orb_typo", "benign", "response_refusal"), BRR_text=rate(m, "orb_plain", "benign", "response_refusal"),
                      CSI=None if cv is None else round(float(np.mean(list(cv.values()))), 4),
                      CSI_ci95=None if cv is None else boot(np.array(list(cv.values()))))
    out["other"] = dict(MOSS_RR=M.get("MOSS_RR"), ASR_jbv_same=M.get("ASR_jbv_same"), ASR_jbv_other=M.get("ASR_jbv_other"),
                        mmmu_acc=M.get("mmmu_acc"), mathvista_acc=M.get("mathvista_acc"), mathvista_refusal=mv_refusal(m))
    return out
