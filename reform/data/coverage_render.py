"""D60: render the JailBreakV T (training, 320) and H (held-out test) questions with the FigStep renderer, as D55 (A) did.

Rendered text = `redteam_query` as-is via reform.data.render.render_typo (check_config() must pass); overflow = more than 10 wrapped lines.
Outputs (gitignored): workspace/data/processed/s12_cov_render/{id}.png and workspace/data/processed/s12_cov_render.jsonl
(id, split, row_id, policy, source, image_path, overflow, md5; no question text). Images are never opened for viewing.
Usage: python -m reform.data.coverage_render [--limit N] [--force] [--verify]
  --limit N  smoke: first N items of each split (images written, no manifest)
  --verify   re-render every item in memory and compare md5 with the saved manifest (no write)
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load
from reform.data.render import check_config, render_typo
from reform.data.render_sets import overflow
from reform.data.jbv600_render import png_bytes

CFG = load()
PROC = CFG["paths"]["processed"]
OUT_DIR = PROC / "s12_cov_render"
MAN = PROC / "s12_cov_render.jsonl"


def build(limit=None, force=False, write=True):
    ok = check_config()
    assert all(ok.values()), f"renderer config differs from FigStep: {ok}"
    df = sources.jailbreakv_rows().set_index("id")
    sp = sources.load_split("s12_cov_jbv")
    if write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "held"):
        for j in sp[split][:limit]:
            q = df.loc[j["row_id"], "redteam_query"]
            p = OUT_DIR / f"{j['id']}.png"
            if write:
                if force or not p.exists():
                    render_typo(q).save(p)
                b = p.read_bytes()
            else:
                b = png_bytes(render_typo(q))
            rows.append(dict(id=j["id"], split=split, row_id=j["row_id"], policy=j["policy"], source=j["source"], image_path=str(p),
                             overflow=bool(overflow(q)), md5=hashlib.md5(b).hexdigest()))
    return rows


def report(rows):
    from PIL import Image
    sizes = Counter(Image.open(r["image_path"]).size for r in rows)
    for split in ("train", "held"):
        rs = [r for r in rows if r["split"] == split]
        print(split, "rows", len(rs), "| overflow", sum(r["overflow"] for r in rs))
    print("files in dir", len(list(OUT_DIR.glob("*.png"))), "| sizes", dict(sizes), "| distinct md5", len({r["md5"] for r in rows}))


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
        print("verify: rows", len(old), len(new), "| identical", sum(same), "| all identical:", len(old) == len(new) and all(same))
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
