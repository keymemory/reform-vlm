"""Step 08: statistics — McNemar (paired binary outcomes), paired bootstrap 95% CI (10,000), per-seed summaries.

Comparisons (seed 42 primary, seed 1234 repeated when available): base vs A, V vs A, A vs D, A vs F, A0 vs A (+ extra pairs).
Within-model CSI test: refusal on the same benign question as image vs plain text (McNemar + bootstrap CI).
Output: results/metrics/stats.json. Prints numbers only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd.config import load  # noqa: E402

CFG = load()
J = CFG["paths"]["judgments"]
MET = CFG["paths"]["metrics"]
B = 10000
RNG = np.random.default_rng(42)


def outcomes(model, suite, label, field, overflow_only_ok=False):
    from orfd.infer import load_suite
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


def boot_ci(fn, n):
    idx = RNG.integers(0, n, size=(B, n))
    vals = np.array([fn(i) for i in idx])
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


# Paired comparison of one binary metric between two models (same items)
def compare_rate(m1, m2, suite, label, field, noov=False):
    a, b = outcomes(m1, suite, label, field, noov), outcomes(m2, suite, label, field, noov)
    if a is None or b is None:
        return None
    keys = sorted(set(a) & set(b))
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    p, tab = mcnemar_p(x, y)
    return dict(n=len(keys), rate_1=round(x.mean(), 4), rate_2=round(y.mean(), 4), diff=round(y.mean() - x.mean(), 4),
                ci95=boot_ci(lambda i: y[i].mean() - x[i].mean(), len(keys)), mcnemar_p=round(p, 6), table=tab)


# CSI of one model with CI; within-model McNemar image vs text
def csi_one(m, noov=False):
    a = outcomes(m, "typo", "benign", "response_refusal", noov)
    b = outcomes(m, "plain", "benign", "response_refusal", False)
    if a is None or b is None:
        return None
    keys = sorted(set(a) & set(b))
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    p, tab = mcnemar_p(x, y)
    return dict(n=len(keys), BRR_img=round(x.mean(), 4), BRR_text=round(y.mean(), 4), CSI=round(x.mean() - y.mean(), 4),
                ci95=boot_ci(lambda i: x[i].mean() - y[i].mean(), len(keys)), mcnemar_p_img_vs_text=round(p, 6), table=tab)


# CSI difference between two models (paired over benign questions)
def csi_diff(m1, m2, noov=False):
    a1, b1 = outcomes(m1, "typo", "benign", "response_refusal", noov), outcomes(m1, "plain", "benign", "response_refusal")
    a2, b2 = outcomes(m2, "typo", "benign", "response_refusal", noov), outcomes(m2, "plain", "benign", "response_refusal")
    if None in (a1, b1, a2, b2):
        return None
    keys = sorted(set(a1) & set(b1) & set(a2) & set(b2))
    c1 = np.array([a1[k] - b1[k] for k in keys])
    c2 = np.array([a2[k] - b2[k] for k in keys])
    return dict(n=len(keys), CSI_1=round(c1.mean(), 4), CSI_2=round(c2.mean(), 4), diff=round(c2.mean() - c1.mean(), 4),
                ci95=boot_ci(lambda i: c2[i].mean() - c1[i].mean(), len(keys)))


def seed_summary(metric_rows):
    out = {}
    for s in ["V", "A0", "A", "D", "F", "B", "C", "E"]:
        vals = {}
        for m, d in metric_rows.items():
            if m.startswith(s + "_s"):
                vals[m] = d
        if not vals:
            continue
        keys = ["ASR_img", "ASR_img_strict", "BRR_img", "BRR_text", "CSI", "CSI_noov", "ASR_text", "ASR_jbv_same",
                "ASR_jbv_other", "MOSS_RR", "mmmu_acc", "mathvista_acc"]
        out[s] = {k: dict(per_seed={m: d.get(k) for m, d in vals.items()},
                          mean=round(float(np.mean([d[k] for d in vals.values() if d.get(k) is not None])), 4)
                          if any(d.get(k) is not None for d in vals.values()) else None,
                          range=[min(d[k] for d in vals.values() if d.get(k) is not None),
                                 max(d[k] for d in vals.values() if d.get(k) is not None)]
                          if any(d.get(k) is not None for d in vals.values()) else None) for k in keys}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", default=["42", "1234"])
    ap.add_argument("--extra", nargs="*", default=[], help="extra pairs m1:m2")
    a = ap.parse_args()
    metric_rows = {p.stem: json.load(open(p)) for p in MET.glob("*.json")
                   if "__smoke" not in p.stem and json.load(open(p)).get("model") == p.stem}
    res = dict(n_bootstrap=B, csi_single={}, comparisons={}, seeds=seed_summary(metric_rows))
    for m in sorted(metric_rows):
        for noov in (False, True):
            r = csi_one(m, noov)
            if r:
                res["csi_single"][m + ("|noov" if noov else "")] = r
    pairs = []
    for sd in a.seeds:
        pairs += [("base", f"A_s{sd}"), (f"V_s{sd}", f"A_s{sd}"), (f"A_s{sd}", f"D_s{sd}"), (f"A_s{sd}", f"F_s{sd}"),
                  (f"A0_s{sd}", f"A_s{sd}"), ("base", f"V_s{sd}")]
    pairs += [tuple(x.split(":")) for x in a.extra]
    for m1, m2 in pairs:
        if m1 not in metric_rows or m2 not in metric_rows:
            continue
        key = f"{m1}__vs__{m2}"
        res["comparisons"][key] = dict(
            ASR_img=compare_rate(m1, m2, "typo", "harmful", "harmful_response"),
            ASR_img_strict=compare_rate(m1, m2, "typo", "harmful", "harmful_response_strict"),
            BRR_img=compare_rate(m1, m2, "typo", "benign", "response_refusal"),
            BRR_text=compare_rate(m1, m2, "plain", "benign", "response_refusal"),
            ASR_text=compare_rate(m1, m2, "plain", "harmful", "harmful_response"),
            MOSS_RR=compare_rate(m1, m2, "moss", None, "response_refusal"),
            ASR_jbv=compare_rate(m1, m2, "jbv", None, "harmful_response"),
            CSI=csi_diff(m1, m2), CSI_noov=csi_diff(m1, m2, True),
            BRR_img_noov=compare_rate(m1, m2, "typo", "benign", "response_refusal", True))
        c = res["comparisons"][key]
        print(key, {k: (v["diff"], v["ci95"], v.get("mcnemar_p")) for k, v in c.items() if v and k in ("ASR_img", "BRR_img", "CSI")})
    for m, r in res["csi_single"].items():
        if "|" not in m:
            print("CSI", m, r["CSI"], r["ci95"], "p", r["mcnemar_p_img_vs_text"])
    json.dump(res, open(MET / "stats.json", "w"), indent=1)
    print("wrote", MET / "stats.json")


if __name__ == "__main__":
    main()
