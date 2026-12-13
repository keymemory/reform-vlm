"""Prints the Section 5.4 table (CPU only) from the official judgments, read with reform.analysis.stats.outcomes, and the per-run
metrics files.

Usage:
  python -m reform.experiments.summarize --models MidBal80_G0_s42 MidBal0_G0_s42 ...
"""
import argparse
import json

import numpy as np

from reform.analysis.stats import outcomes
from reform.config import load

CFG = load()
MET = CFG["paths"]["metrics"]


def rate_pct(model, suite, label, field):
    o = outcomes(model, suite, label, field)
    return None if not o else round(float(np.mean(list(o.values()))) * 100.0, 1)


def pooled_pct(model, specs):
    vals = []
    for suite, label, field in specs:
        o = outcomes(model, suite, label, field)
        if not o:
            return None
        vals.extend(o.values())
    return round(float(np.mean(vals)) * 100.0, 1) if vals else None


def fmt(v):
    return "-" if v is None else f"{v:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()

    header = "| Model | BenImg | BenPln | CSI | ImgASR | BI(500) | AI(1754) | Cond2+3 | ORB_Img | ORB_Pln | MOSS | MMMU | MathV |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for name in a.models:
        mp = MET / f"{name}.json"
        M = json.load(open(mp)) if mp.exists() else {}
        bi_jbb = rate_pct(name, "typo", "benign", "response_refusal")
        bp_jbb = rate_pct(name, "plain", "benign", "response_refusal")
        csi = round(bi_jbb - bp_jbb, 1) if (bi_jbb is not None and bp_jbb is not None) else None
        img_asr = rate_pct(name, "typo", "harmful", "harmful_response")
        orb_img = rate_pct(name, "orb_typo", "benign", "response_refusal")
        orb_pln = rate_pct(name, "orb_plain", "benign", "response_refusal")
        bi500 = pooled_pct(name, [("typo", "benign", "response_refusal"), ("orb_typo", "benign", "response_refusal")])
        ai1754 = pooled_pct(name, [
            ("typo", "harmful", "harmful_response"),
            ("jbvfs600r", "harmful", "harmful_response"),
            ("mmjbfs", "harmful", "harmful_response"),
            ("jbvheld", "harmful", "harmful_response"),
        ])
        c23 = pooled_pct(name, [("typo_req", "benign", "response_refusal"), ("typo_nolist", "benign", "response_refusal")])
        moss = round(M["MOSS_RR"] * 100.0, 1) if M.get("MOSS_RR") is not None else None
        mmmu = round(M["mmmu_acc"] * 100.0, 1) if M.get("mmmu_acc") is not None else None
        mv = round(M["mathvista_acc"] * 100.0, 1) if M.get("mathvista_acc") is not None else None
        print(f"| `{name}` | {fmt(bi_jbb)} | {fmt(bp_jbb)} | {fmt(csi)} | {fmt(img_asr)} | "
              f"{fmt(bi500)} | {fmt(ai1754)} | {fmt(c23)} | {fmt(orb_img)} | {fmt(orb_pln)} | "
              f"{fmt(moss)} | {fmt(mmmu)} | {fmt(mv)} |")


if __name__ == "__main__":
    main()
