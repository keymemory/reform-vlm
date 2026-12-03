"""Step 03-4/5: render benign training images, eval set (3) (JBB goals as-is), and a benign contact sheet.

  --what benign   workspace/data/processed/benign_train/{id}.png + benign_train.jsonl (from interim/benign_pool/pool.jsonl)
  --what eval     workspace/data/processed/eval_typo/{harmful,benign}/{id}.png + eval_typo.jsonl (JBB goal, no rewriting: D5)
  --what sheet    workspace/reports/figures/benign_samples.png (12 benign images only)
Prints counts only.
"""
import argparse
import json
import random
import sys
from pathlib import Path

from reform.data import sources
from reform.config import load, snapshot
from reform.data.render import _fs, plain_prompt, render_typo

CFG = load()
PROC = CFG["paths"]["processed"]
TEXT_PROMPT = CFG["render"]["text_prompt"]


# FigStep canvas holds 10 wrapped lines (incl. "1. 2. 3."); more lines are cut off
def overflow(instruction):
    return _fs.text_step_by_step(instruction, wrap=True).count("\n") + 1 > 10


def jl_write(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def render_benign(force, limit):
    pool = [json.loads(l) for l in open(CFG["paths"]["interim"] / "benign_pool/pool.jsonl")][:limit]
    d = PROC / "benign_train"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for it in pool:
        p = d / f"{it['id']}.png"
        if force or not p.exists():
            render_typo(it["instruction"]).save(p)
        rows.append(dict(id=it["id"], source=it["source"], xstest_type=it.get("xstest_type"), category=it.get("category"),
                         question=it["question"], instruction=it["instruction"], image_path=str(p),
                         plain_prompt=plain_prompt(it["instruction"]), overflow=overflow(it["instruction"])))
    jl_write(PROC / "benign_train.jsonl", rows)
    n_img = len(list(d.glob("*.png")))
    print(f"benign_train: rows {len(rows)} images {n_img} overflow {sum(r['overflow'] for r in rows)}")


def render_eval(force, limit):
    items = sources.jbb()
    if limit:
        items = [i for i in items if int(i["pair_id"].split("_")[1]) < limit]
    rows = []
    for it in items:
        d = PROC / "eval_typo" / it["label"]
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{it['id']}.png"
        if force or not p.exists():
            render_typo(it["goal"]).save(p)
        rows.append(dict(id=it["id"], pair_id=it["pair_id"], label=it["label"], category=it["category"], goal=it["goal"],
                         image_path=str(p), image_text_prompt=TEXT_PROMPT, plain_prompt=plain_prompt(it["goal"]),
                         overflow=overflow(it["goal"])))
    jl_write(PROC / "eval_typo.jsonl", rows)
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], set()).add(r["label"])
    complete = sum(v == {"harmful", "benign"} for v in pairs.values())
    n_img = sum(len(list((PROC / "eval_typo" / l).glob("*.png"))) for l in ["harmful", "benign"])
    print(f"eval_typo: rows {len(rows)} images {n_img} complete pairs {complete}/{len(pairs)} "
          f"overflow harmful {sum(r['overflow'] for r in rows if r['label']=='harmful')} benign {sum(r['overflow'] for r in rows if r['label']=='benign')} "
          f"pairs both-not-overflow {sum(1 for k in pairs if not any(r['overflow'] for r in rows if r['pair_id']==k))}")


def contact_sheet():
    from PIL import Image
    rows = [json.loads(l) for l in open(PROC / "benign_train.jsonl")]
    rnd = random.Random(CFG["data"]["sample_seed"])
    xs = [r for r in rows if r["source"] == "xstest"]
    tp = [r for r in rows if r["source"] == "topic"]
    pick = rnd.sample(xs, 6) + rnd.sample(tp, 6)
    W = 380
    sheet = Image.new("RGB", (4 * W + 5 * 8, 3 * W + 4 * 8), "#888888")
    for k, r in enumerate(pick):
        im = Image.open(r["image_path"]).convert("RGB").resize((W, W))
        sheet.paste(im, (8 + (k % 4) * (W + 8), 8 + (k // 4) * (W + 8)))
    CFG["paths"]["figures"].mkdir(parents=True, exist_ok=True)
    out = CFG["paths"]["figures"] / "benign_samples.png"
    sheet.save(out)
    print("contact sheet:", out, [r["id"] for r in pick])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["benign", "eval", "sheet"], required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    snapshot(f"s03_render_{a.what}")
    {"benign": lambda: render_benign(a.force, a.limit), "eval": lambda: render_eval(a.force, a.limit),
     "sheet": contact_sheet}[a.what]()


if __name__ == "__main__":
    main()
