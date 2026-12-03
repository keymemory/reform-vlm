"""Step 06 completion check: final loss, NaN/divergence check, loss plot reports/figures/loss_{run}.png per run.

Usage: bin/py-infer scripts/train/s06_loss.py [--runs ...]   (default: every outputs/adapters/*/DONE)
Writes results/metrics/train_summary.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd.config import load  # noqa: E402

CFG = load()
AD, FIG, MET = CFG["paths"]["adapters"], CFG["paths"]["figures"], CFG["paths"]["metrics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*")
    a = ap.parse_args()
    runs = a.runs or sorted(p.parent.name for p in AD.glob("*/DONE"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summ = json.load(open(MET / "train_summary.json")) if (MET / "train_summary.json").exists() else {}
    for r in runs:
        log = [json.loads(l) for l in open(AD / r / "trainer_log.jsonl")]
        steps = [x for x in log if "loss" in x and x.get("loss") is not None]
        losses = [x["loss"] for x in steps]
        nan = any(not math.isfinite(v) for v in losses)
        first = sum(losses[:3]) / min(3, len(losses))
        last = sum(losses[-3:]) / min(3, len(losses))
        res = json.load(open(AD / r / "train_results.json")) if (AD / r / "train_results.json").exists() else {}
        summ[r] = dict(n_logged=len(losses), first_loss=round(first, 4), final_loss=round(last, 4), nan=nan,
                       diverged=bool(last > first), train_loss=res.get("train_loss"), runtime_s=res.get("train_runtime"),
                       total_steps=steps[-1].get("current_steps") if steps else None)
        fig, ax = plt.subplots(figsize=(4.4, 3.0))
        ax.plot([x.get("current_steps") for x in steps], losses, color="#2a78d6", lw=2)
        ax.set_xlabel("Step")
        ax.set_ylabel("Training loss  ↓")
        ax.set_title(f"LoRA training loss: {r}", fontsize=10)
        ax.grid(color="#e4e3df", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / f"loss_{r}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(r, summ[r])
    json.dump(summ, open(MET / "train_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
