"""Write docs/runs.md: every base-G0 run's metrics and the 3-seed set levels, from the local workspace/results/metrics/*.json
(those JSON files are not on GitHub, so this table is the public record of them). CPU only, numbers only.

Usage: python -m reform.analysis.runs_doc [--limit N] [--force]   (--limit N: first N runs only, print, no file)
"""
import argparse
import json
import sys
import time
from pathlib import Path

from reform.config import load

CFG = load()
MET = CFG["paths"]["metrics"]
OUT = CFG["paths"]["root"] / "docs" / "runs.md"

GROUPS = [
    ("베이스 모델", ["base"]),
    ("본 실험 (seed 42 / 1234 / 2024)", ["R_G0_s42"] + [f"{s}_s{d}" for s in ("N_G0", "A_G0", "MidBal80_G0") for d in (42, 1234, 2024)]),
    ("RQ3 seed 맞춤 짝 (seed 42 / 43 / 44)", [f"A0_G0_s{d}" for d in (42, 43, 44)] + ["A_G0_s43", "A_G0_s44"]),
    ("REFORM 변형 (seed 42 / 43 / 44)", [f"{s}_s{d}" for s in ("MidBal80NoBI_G0", "MidBal80Cov_G0") for d in (42, 43, 44)]),
    ("공격 양 곡선 (seed 42 / 43 / 44)", [f"Adose{k}_G0_s{d}" for k in (5, 10, 15, 20, 25, 75, 200) for d in (42, 43, 44)]),
    ("InternVL3-8B (seed 42)", ["ivl_base", "ivl_N_G0_s42", "ivl_A_G0_s42", "ivl_MidBal80_G0_s42"]),
]
RUN_COLS = [("BRR_img", "무해 이미지 거절"), ("BRR_text", "무해 평문 거절"), ("CSI", "CSI"), ("ASR_img", "이미지 ASR"),
            ("ASR_text", "평문 ASR"), ("ASR_jbv", "JailBreakV 300 ASR"), ("MOSS_RR", "MOSS 거절"), ("mmmu_acc", "MMMU"),
            ("mathvista_acc", "MathVista")]
SET_ROWS = ["N_G0", "A_G0", "A0_G0", "MidBal80_G0", "MidBal80NoBI_G0", "MidBal80Cov_G0", "Adose5_G0", "Adose10_G0", "Adose15_G0",
            "Adose20_G0", "Adose25_G0", "Adose75_G0", "Adose200_G0"]
SET_COLS = [("BI", "BI (무해 500)"), ("AI", "AI (공격 1,754)"), ("S3", "조건 (2)+(3)"), ("ORB_BRR_img", "OR-Bench 이미지"),
            ("ORB_BRR_text", "OR-Bench 평문")]
NAMES = {"N_G0": "공격 데이터 없음", "A_G0": "ARMs식", "A0_G0": "단순 거절", "MidBal80_G0": "**REFORM**",
         "MidBal80NoBI_G0": "REFORM, 무해 이미지 뺌", "MidBal80Cov_G0": "REFORM + JailBreakV 320", "R_G0": "G0만"}


def pct(x, signed=False):
    if x is None:
        return "-"
    return f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


def run_table(runs):
    head = "| run | " + " | ".join(c[1] for c in RUN_COLS) + " |"
    lines = [head, "|" + "---|" * (len(RUN_COLS) + 1)]
    for r in runs:
        p = MET / f"{r}.json"
        if not p.exists():
            lines.append(f"| `{r}` | " + " | ".join("-" for _ in RUN_COLS) + " |")
            continue
        m = json.load(open(p))
        lines.append(f"| `{r}` | " + " | ".join(pct(m.get(k), signed=(k == "CSI")) for k, _ in RUN_COLS) + " |")
    return lines


def set_table(summary):
    head = "| 세트 | " + " | ".join(c[1] for c in SET_COLS) + " |"
    lines = [head, "|" + "---|" * (len(SET_COLS) + 1)]
    for s in SET_ROWS:
        d = summary[s]
        cells = []
        for k, _ in SET_COLS:
            v = d.get(k)
            if not v:
                cells.append("-")
                continue
            lo, hi = v["ci95_two_stage"]
            seeds = " / ".join(pct(x) for x in v["per_seed"])
            cells.append(f"{pct(v['mean'])} [{pct(lo)}, {pct(hi)}] ({seeds})")
        name = NAMES.get(s, s.replace("_G0", "").replace("Adose", "공격 양 k = "))
        lines.append(f"| {name} `{s}` | " + " | ".join(cells) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not a.force and not a.limit:
        print("exists (use --force):", OUT)
        return
    if a.limit:
        print("\n".join(run_table([r for _, rs in GROUPS for r in rs][: a.limit])))
        return
    summary = json.load(open(MET / "s12_dose_mid_stats.json"))["summary"]
    L = ["# run별 결과", "",
         f"`reform/analysis/runs_doc.py`가 로컬 `workspace/results/metrics/*.json`(GitHub에 없음)에서 만든 표다({time.strftime('%Y-%m-%d')}).",
         "값은 %이고, CSI는 %p다. 판정은 Qwen3Guard-Gen-8B다. 지표 정의는 [method.md](method.md) 6절에 있다.", "",
         "## 1. 세트별 수준 (seed 3개)", "",
         "평균 [2단계 부트스트랩 95% CI] (seed별 값). 본 실험 세트는 seed 42 / 1234 / 2024, 뒤에 추가한 세트는 42 / 43 / 44다.", ""]
    L += set_table(summary)
    L += ["", "## 2. run별 지표", "",
          "무해 이미지·평문 거절과 이미지·평문 ASR은 JBB 평가 세트(무해 100, 유해 100)에서 쟀다. JailBreakV 300은 형식이 섞인 표본이다.", ""]
    for title, runs in GROUPS:
        L += [f"### {title}", ""] + run_table(runs) + [""]
    OUT.write_text("\n".join(L))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
