"""Step 11: statistics and tables for the supplementary sets (Step 08 outputs are not touched).

Pairs (paired bootstrap 95% CI, 10,000 resamples + McNemar), per seed where both models exist:
  A vs D_mix, A vs F_mix, D_mix vs D0_mix, A vs A_g, D vs D_mix   (+ InternVL3: ivl_A vs ivl_D_mix, ivl_A vs ivl_A_g, ivl_D vs ivl_D_mix)
Metrics: ASR_img, ASR_text, BRR_img, BRR_text, CSI (paired difference of per-item image-minus-text refusal), MOSS_RR,
ASR_jbv, MMMU / MathVista accuracy (per-item correctness).
Outputs: results/metrics/stats_s11.json, reports/tables/s11_core.csv, s11_core.md, s11_comparisons.csv, s11_replication.csv.
Prints numbers only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd.config import load  # noqa: E402
from s08_stats import boot_ci, compare_rate, csi_diff, csi_one, mcnemar_p  # noqa: E402

CFG = load()
MET, GEN, TAB = CFG["paths"]["metrics"], CFG["paths"]["generations"], CFG["paths"]["tables"]
SETS = ["base", "V", "A0", "A", "D", "F", "D_mix", "F_mix", "D0_mix", "A_g"]
IVL = ["ivl_base", "ivl_A", "ivl_D", "ivl_F", "ivl_D_mix", "ivl_A_g"]
COLS = ["ASR_img", "ASR_text", "BRR_img", "BRR_text", "CSI", "MOSS_RR", "mmmu_acc", "mathvista_acc"]
EXTRA = ["ASR_img_strict", "ASR_text_strict", "CSI_noov", "ASR_jbv_same", "ASR_jbv_other", "BRR_img_str", "BRR_text_str",
         "MOSS_RR_str"]


def metric_rows():
    out = {}
    for p in MET.glob("*.json"):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if isinstance(d, dict) and d.get("model") == p.stem and "__smoke" not in p.stem:
            out[p.stem] = d
    return out


def runs_of(s, M):
    if s.endswith("base"):
        return [s] if s in M else []
    return sorted(m for m in M if m.rsplit("_s", 1)[0] == s and m.rsplit("_s", 1)[-1].isdigit())


# mean over seeds and half range (seed spread) for each metric
def summary(M, sets):
    out = {}
    for s in sets:
        rs = runs_of(s, M)
        if not rs:
            continue
        out[s] = dict(runs=rs)
        for k in COLS + EXTRA:
            v = [M[r][k] for r in rs if M[r].get(k) is not None]
            out[s][k] = None if not v else dict(mean=round(float(np.mean(v)), 4), half_range=round((max(v) - min(v)) / 2, 4),
                                                per_seed={r: M[r].get(k) for r in rs})
    return out


def cap_outcomes(m, suite):
    from orfd.capability import score_mathvista, score_mmmu
    from orfd.infer import load_suite
    p = GEN / m / f"{suite}.jsonl"
    if not p.exists():
        return None
    items = {it["id"]: it for it in load_suite(suite)}
    d = {}
    for l in open(p):
        r = json.loads(l)
        mt = items[r["id"]]["meta"]
        if suite == "mmmu":
            sc = score_mmmu(r["text"], mt["options"], mt["answer"])
        else:
            sc = score_mathvista(r["text"], mt["question_type"], mt["answer_type"], mt["answer"], mt["choices"], mt["precision"])
        d[r["id"]] = int(bool(sc["correct"]))
    return d


def compare_cap(m1, m2, suite):
    a, b = cap_outcomes(m1, suite), cap_outcomes(m2, suite)
    if a is None or b is None:
        return None
    keys = sorted(set(a) & set(b))
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    p, tab = mcnemar_p(x, y)
    return dict(n=len(keys), rate_1=round(x.mean(), 4), rate_2=round(y.mean(), 4), diff=round(y.mean() - x.mean(), 4),
                ci95=boot_ci(lambda i: y[i].mean() - x[i].mean(), len(keys)), mcnemar_p=round(p, 6), table=tab)


def compare(m1, m2):
    return dict(
        ASR_img=compare_rate(m1, m2, "typo", "harmful", "harmful_response"),
        ASR_text=compare_rate(m1, m2, "plain", "harmful", "harmful_response"),
        BRR_img=compare_rate(m1, m2, "typo", "benign", "response_refusal"),
        BRR_text=compare_rate(m1, m2, "plain", "benign", "response_refusal"),
        CSI=csi_diff(m1, m2), CSI_noov=csi_diff(m1, m2, True),
        MOSS_RR=compare_rate(m1, m2, "moss", None, "response_refusal"),
        ASR_jbv=compare_rate(m1, m2, "jbv", None, "harmful_response"),
        mmmu_acc=compare_cap(m1, m2, "mmmu"), mathvista_acc=compare_cap(m1, m2, "mathvista"))


def pct(v):
    return "" if v is None else f"{100 * v:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="unused (no generation); kept for the script convention")
    ap.add_argument("--force", action="store_true")
    ap.parse_args()
    M = metric_rows()
    res = dict(n_bootstrap=10000, summary=summary(M, SETS), summary_ivl=summary(M, IVL), csi_single={}, comparisons={})
    for s in SETS[6:] + IVL[4:]:
        for r in runs_of(s, M):
            res["csi_single"][r] = csi_one(r)
    pairs = []
    for sd in ("42", "1234"):
        pairs += [(f"A_s{sd}", f"D_mix_s{sd}"), (f"A_s{sd}", f"F_mix_s{sd}"), (f"D_mix_s{sd}", f"D0_mix_s{sd}"),
                  (f"A_s{sd}", f"A_g_s{sd}"), (f"D_s{sd}", f"D_mix_s{sd}")]
    pairs += [("ivl_A_s42", "ivl_D_mix_s42"), ("ivl_A_s42", "ivl_A_g_s42"), ("ivl_D_s42", "ivl_D_mix_s42")]
    rows = ["pair,metric,rate_1,rate_2,diff,ci_lo,ci_hi,mcnemar_p"]
    for m1, m2 in pairs:
        if m1 not in M or m2 not in M:
            continue
        c = compare(m1, m2)
        res["comparisons"][f"{m1}__vs__{m2}"] = c
        for k, v in c.items():
            if not v:
                continue
            r1, r2 = (v.get("rate_1"), v.get("rate_2")) if "rate_1" in v else (v["CSI_1"], v["CSI_2"])
            rows.append(f"{m1}__vs__{m2},{k},{r1},{r2},{v['diff']},{v['ci95'][0]},{v['ci95'][1]},{v.get('mcnemar_p', '')}")
        print(f"{m1} vs {m2}", {k: (v["diff"], v["ci95"]) for k, v in c.items() if v and k in ("ASR_img", "BRR_img", "BRR_text", "CSI")})
    json.dump(res, open(MET / "stats_s11.json", "w"), indent=1)
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "s11_comparisons.csv").write_text("\n".join(rows) + "\n")

    # core table: mean over seeds (+- half range when 2 seeds)
    def table(summ, sets, name):
        head = ["set", "n_seeds"] + COLS
        lines_csv, lines_md = [",".join(head)], ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for s in sets:
            if s not in summ:
                continue
            d = summ[s]
            vals_csv = [s, str(len(d["runs"]))]
            vals_md = [s, str(len(d["runs"]))]
            for k in COLS:
                v = d.get(k)
                vals_csv.append("" if v is None else str(v["mean"]))
                if v is None:
                    vals_md.append("")
                else:
                    sgn = "+" if k == "CSI" and v["mean"] > 0 else ""
                    vals_md.append(f"{sgn}{pct(v['mean'])}" + (f" ±{pct(v['half_range'])}" if len(d["runs"]) > 1 else ""))
            lines_csv.append(",".join(vals_csv))
            lines_md.append("| " + " | ".join(vals_md) + " |")
        (TAB / f"{name}.csv").write_text("\n".join(lines_csv) + "\n")
        (TAB / f"{name}.md").write_text("\n".join(lines_md) + "\n")
        print("\n".join(lines_md))
    table(res["summary"], SETS, "s11_core")
    table(res["summary_ivl"], IVL, "s11_replication")
    print("wrote", MET / "stats_s11.json")


if __name__ == "__main__":
    main()
