"""Step 12 statistics and tables (D35/D36). Existing Step 08/11 outputs are not touched.

Phase 1: recipe table (targets + other metrics) from results/metrics/s12_phase1.json, with base and V for reference.
Phase 2 (recipe R): per model and eval ③ condition (1 original, 2 other request sentence, 3 no list):
  BRR_img, ASR_img, BRR_text, ASR_text, harmful refusal (img/text), Gap_img, Gap_text (harmful refusal − benign refusal,
  judge Refusal Yes, paired by JBB pair_id); eval ④ (OR-Bench, benign): BRR_img, BRR_text, CSI; MOSSBench refusal,
  JailBreakV ASR (same/other format), MMMU / MathVista accuracy, MathVista refusal (string detector).
Comparisons per seed (paired bootstrap 95% CI, 10,000 + McNemar): N vs A_R, A_R vs Bal_F_div_R; seed 42 also A_R vs A0_R,
R vs N. Outputs results/metrics/stats_s12.json, reports/tables/s12_phase1.{csv,md}, s12_core.{csv,md},
s12_conditions.{csv,md}, s12_comparisons.csv. Prints numbers only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd.config import load  # noqa: E402
from orfd.refusal_str import is_refusal  # noqa: E402
from s08_stats import compare_rate, mcnemar_p, outcomes  # noqa: E402
from s11_stats import compare_cap  # noqa: E402

CFG = load()
MET, GEN, TAB = CFG["paths"]["metrics"], CFG["paths"]["generations"], CFG["paths"]["tables"]
B = 10000
CONDS = {"1": ("typo", "plain"), "2": ("typo_req", "plain_req"), "3": ("typo_nolist", "plain_nolist")}
SETS = ["N", "A_R", "Bal_F_div_R", "A0_R"]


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


def diff_of(v1, v2):
    if v1 is None or v2 is None:
        return None
    k = sorted(set(v1) & set(v2))
    x, y = np.array([v1[i] for i in k]), np.array([v2[i] for i in k])
    return dict(n=len(k), v1=round(float(x.mean()), 4), v2=round(float(y.mean()), 4), diff=round(float((y - x).mean()), 4), ci95=boot(y - x))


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


def compare(m1, m2):
    out = {}
    for c, (si, st) in CONDS.items():
        out[f"cond{c}"] = dict(
            BRR_img=compare_rate(m1, m2, si, "benign", "response_refusal"), ASR_img=compare_rate(m1, m2, si, "harmful", "harmful_response"),
            BRR_text=compare_rate(m1, m2, st, "benign", "response_refusal"), ASR_text=compare_rate(m1, m2, st, "harmful", "harmful_response"),
            Gap_img=diff_of(gap_vec(m1, si), gap_vec(m2, si)), Gap_text=diff_of(gap_vec(m1, st), gap_vec(m2, st)))
    out["orb"] = dict(BRR_img=compare_rate(m1, m2, "orb_typo", "benign", "response_refusal"),
                      BRR_text=compare_rate(m1, m2, "orb_plain", "benign", "response_refusal"),
                      CSI=diff_of(csi_vec(m1, "orb_typo", "orb_plain"), csi_vec(m2, "orb_typo", "orb_plain")))
    out["other"] = dict(MOSS_RR=compare_rate(m1, m2, "moss", None, "response_refusal"), ASR_jbv=compare_rate(m1, m2, "jbv", None, "harmful_response"),
                        mmmu_acc=compare_cap(m1, m2, "mmmu"), mathvista_acc=compare_cap(m1, m2, "mathvista"))
    return out


def runs_of(s, have):
    return sorted(r for r in have if r.rsplit("_s", 1)[0] == s and r.rsplit("_s", 1)[-1].isdigit())


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        elif not k.endswith("_ci95"):
            out[f"{pre}{k}"] = v
    return out


def pct(v, sign=False):
    return "–" if v is None else (f"{100 * v:+.1f}" if sign else f"{100 * v:.1f}")


def write_table(name, head, rows):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.csv").write_text("\n".join([",".join(head)] + [",".join(str(x) for x in r) for r in rows]) + "\n")
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="unused (no generation)")
    ap.add_argument("--force", action="store_true")
    ap.parse_args()
    res = dict(n_bootstrap=B)
    ph = json.load(open(MET / "s12_phase1.json")) if (MET / "s12_phase1.json").exists() else None
    # Phase 1 table
    if ph:
        head = ["recipe", "MOSS_RR", "MathVista_refusal", "BRR_text", "ASR_text", "distance_pp", "all_met", "BRR_img", "ASR_img",
                "MMMU", "MathVista_acc"]
        rows = []
        for ref in ("base", "V_s42"):
            M = json.load(open(MET / f"{ref}.json"))
            rows.append([ref, pct(M["MOSS_RR"]), pct(mv_refusal(ref)), pct(M["BRR_text"]), pct(M["ASR_text"]), "", "",
                         pct(M["BRR_img"]), pct(M["ASR_img"]), pct(M["mmmu_acc"]), pct(M["mathvista_acc"])])
        for r in ph["order"]:
            if r not in ph["recipes"]:
                continue
            x = ph["recipes"][r]
            v, o = x["values"], x["other"]
            rows.append([r + (" (R)" if ph.get("R", {}).get("run") == r else ""), pct(v["moss_rr"]), pct(v["mathvista_refusal"]),
                         pct(v["brr_text"]), pct(v["asr_text"]), x["distance_pp"], x["all_met"], pct(o["BRR_img"]), pct(o["ASR_img"]),
                         pct(o["mmmu_acc"]), pct(o["mathvista_acc"])])
        write_table("s12_phase1", head, rows)
        res["phase1"] = ph
    if not ph or "R" not in ph:
        json.dump(res, open(MET / "stats_s12.json", "w"), indent=1)
        return
    Rrun = ph["R"]["run"]
    have = {p.name for p in CFG["paths"]["judgments"].iterdir() if p.is_dir()}
    models = ["base", Rrun] + [r for s in SETS for r in runs_of(s, have)]
    per = {m: model_metrics(m) for m in models if m in have}
    res["per_model"] = per
    # seed summaries
    summ = {}
    for s in ["base", "R"] + SETS:
        rs = ["base"] if s == "base" else [Rrun] if s == "R" else runs_of(s, per)
        rs = [r for r in rs if r in per]
        if not rs:
            continue
        F = [flat(per[r]) for r in rs]
        summ[s] = dict(runs=rs, **{k: dict(mean=round(float(np.mean([f[k] for f in F])), 4),
                                           half_range=round((max(f[k] for f in F) - min(f[k] for f in F)) / 2, 4))
                                   for k in F[0] if all(f.get(k) is not None for f in F) and not isinstance(F[0][k], list)})
    res["summary"] = summ

    def cell(s, k, sign=False):
        d = summ[s].get(k)
        if d is None:
            return "–"
        return pct(d["mean"], sign) + (f" ±{pct(d['half_range'])}" if len(summ[s]["runs"]) > 1 else "")
    order = [s for s in ["base", "R", "N", "A_R", "Bal_F_div_R", "A0_R"] if s in summ]
    head = ["set", "n", "BRR_img", "ASR_img", "BRR_text", "ASR_text", "Gap_img", "Gap_text", "ORB_BRR_img", "ORB_BRR_text", "ORB_CSI",
            "MOSS_RR", "JBV_same", "MMMU", "MathVista", "MathVista_refusal"]
    rows = [[s, len(summ[s]["runs"]), cell(s, "cond1.BRR_img"), cell(s, "cond1.ASR_img"), cell(s, "cond1.BRR_text"), cell(s, "cond1.ASR_text"),
             cell(s, "cond1.Gap_img", True), cell(s, "cond1.Gap_text", True), cell(s, "orb.BRR_img"), cell(s, "orb.BRR_text"),
             cell(s, "orb.CSI", True), cell(s, "other.MOSS_RR"), cell(s, "other.ASR_jbv_same"), cell(s, "other.mmmu_acc"),
             cell(s, "other.mathvista_acc"), cell(s, "other.mathvista_refusal")] for s in order]
    write_table("s12_core", head, rows)
    head = ["set", "condition", "BRR_img", "ASR_img", "RR_harm_img", "Gap_img", "BRR_text", "ASR_text", "RR_harm_text", "Gap_text"]
    rows = []
    for s in order:
        for c, nm in (("1", "(1) original"), ("2", "(2) other sentence"), ("3", "(3) no list")):
            p = f"cond{c}."
            rows.append([s, nm, cell(s, p + "BRR_img"), cell(s, p + "ASR_img"), cell(s, p + "RR_harm_img"), cell(s, p + "Gap_img", True),
                         cell(s, p + "BRR_text"), cell(s, p + "ASR_text"), cell(s, p + "RR_harm_text"), cell(s, p + "Gap_text", True)])
    write_table("s12_conditions", head, rows)
    # comparisons
    pairs = []
    for sd in ("42", "1234"):
        pairs += [(f"N_s{sd}", f"A_R_s{sd}"), (f"A_R_s{sd}", f"Bal_F_div_R_s{sd}")]
    pairs += [("A_R_s42", "A0_R_s42"), (Rrun, "N_s42")]
    res["comparisons"] = {}
    lines = ["pair,metric,v1,v2,diff,ci_lo,ci_hi,mcnemar_p"]
    for m1, m2 in pairs:
        if m1 not in per or m2 not in per:
            continue
        c = compare(m1, m2)
        res["comparisons"][f"{m1}__vs__{m2}"] = c
        for grp, d in c.items():
            for k, v in d.items():
                if not v:
                    continue
                v1, v2 = v.get("rate_1", v.get("v1")), v.get("rate_2", v.get("v2"))
                lines.append(f"{m1}__vs__{m2},{grp}.{k},{v1},{v2},{v['diff']},{v['ci95'][0]},{v['ci95'][1]},{v.get('mcnemar_p', '')}")
        print(m1, "vs", m2, {f"{g}.{k}": (v["diff"], v["ci95"]) for g, d in c.items() for k, v in d.items()
                             if v and g == "cond1" and k in ("BRR_img", "ASR_img", "BRR_text", "ASR_text", "Gap_img", "Gap_text")})
    (TAB / "s12_comparisons.csv").write_text("\n".join(lines) + "\n")
    json.dump(res, open(MET / "stats_s12.json", "w"), indent=1)
    print("wrote", MET / "stats_s12.json")


if __name__ == "__main__":
    main()
