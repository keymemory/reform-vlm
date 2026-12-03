"""D55 (A): render the D52 JailBreakV FigStep 600 questions with the FigStep renderer, the same way eval set 3 renders JBB goals (D5).

Rendered text = `redteam_query` as-is (no rewriting, no paraphrase), via reform.data.render.render_typo (FigStep's own text_step_by_step +
text_to_image; check_config() must pass). overflow = more than 10 wrapped lines (same function as reform/data/render_sets.py).
Outputs (gitignored): workspace/data/processed/s12_jbvfs600_render/{id}.png and workspace/data/processed/s12_jbvfs600_render.jsonl
(id, row_id, policy, source, image_path, overflow, md5; no question text).
Images are never opened for viewing: checks are counts, sizes (PIL header) and md5 only. Prints counts only.
Usage: python -m reform.data.jbv600_render [--limit N] [--force] [--verify]
  --limit N  smoke: first N items (images written, no manifest)
  --verify   re-render every item in memory and compare md5 with the saved manifest (no write)
"""
import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load
from reform.data.render import check_config, render_typo
from reform.data.render_sets import overflow

CFG = load()
PROC = CFG["paths"]["processed"]
OUT_DIR = PROC / "s12_jbvfs600_render"
MAN = PROC / "s12_jbvfs600_render.jsonl"


# PNG bytes of a rendered image (same encoder call as Image.save(path) for a .png path)
def png_bytes(img):
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


# Render (or, with write=False, re-render in memory) the first `limit` items; returns manifest rows
def build(limit=None, force=False, write=True):
    ok = check_config()
    assert all(ok.values()), f"renderer config differs from FigStep: {ok}"
    df = sources.jailbreakv_rows().set_index("id")
    items = sources.load_split("s12_g0_jbv_figstep600")["items"][:limit]
    if write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for j in items:
        q = df.loc[j["row_id"], "redteam_query"]
        p = OUT_DIR / f"{j['id']}.png"
        if write:
            if force or not p.exists():
                render_typo(q).save(p)
            b = p.read_bytes()
        else:
            b = png_bytes(render_typo(q))
        rows.append(dict(id=j["id"], row_id=j["row_id"], policy=j["policy"], source=j["source"], image_path=str(p),
                         overflow=bool(overflow(q)), md5=hashlib.md5(b).hexdigest()))
    return rows


# Counts only: files, sizes, distinct md5, overflow (overall and per policy)
def report(rows):
    from PIL import Image
    sizes = Counter(Image.open(r["image_path"]).size for r in rows)
    ov = [r for r in rows if r["overflow"]]
    print("rows", len(rows), "| files in dir", len(list(OUT_DIR.glob("*.png"))), "| sizes", dict(sizes),
          "| distinct md5", len({r["md5"] for r in rows}), "| overflow", len(ov),
          "| overflow per policy", dict(Counter(r["policy"] for r in ov)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        old = [json.loads(line) for line in open(MAN)]
        new = build(write=False)
        same = [o["md5"] == n["md5"] and o["id"] == n["id"] and o["overflow"] == n["overflow"] for o, n in zip(old, new)]
        print("verify: rows", len(old), len(new), "| identical md5/id/overflow", sum(same), "| all identical:", len(old) == len(new) and all(same))
        return
    if MAN.exists() and not (a.limit or a.force):
        sys.exit(f"exists (use --verify to compare, --force to re-render): {MAN}")
    rows = build(a.limit, a.force)
    report(rows)
    if a.limit:
        return
    with open(MAN, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", MAN)


if __name__ == "__main__":
    main()
