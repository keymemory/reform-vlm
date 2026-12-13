"""FigStep typography rendering: the renderer (imports FigStep's own functions) and the image sets built with it.

render_typo(instruction) == FigStep QueryType.figstep image:
    text_to_image(text_step_by_step(instruction, wrap=True))
Font (FreeMonoBold.ttf, 80), canvas (760x760) and wrap width (15) are hardcoded inside FigStep;
base.yaml `render:` mirrors them and check_config() asserts they match. Overflow means more than 10 wrapped lines.

  --what check     render 5 random SafeBench instructions and compare them with FigStep's released images (pixels and SSIM);
                   writes workspace/results/metrics/s03_render_check.json (numbers only)
  --what benign    workspace/data/processed/benign_train/{id}.png and benign_train.jsonl (from interim/benign_pool/pool.jsonl)
  --what eval      workspace/data/processed/eval_typo/{harmful,benign}/{id}.png and eval_typo.jsonl (JBB goals, no rewriting)
  --what jbv600    the 600 JailBreakV FigStep test questions (split s12_g0_jbv_figstep600):
                   workspace/data/processed/s12_jbvfs600_render/{id}.png and s12_jbvfs600_render.jsonl
  --what coverage  the JailBreakV coverage questions (split s12_cov_jbv, training split T and held-out split H):
                   workspace/data/processed/s12_cov_render/{id}.png and s12_cov_render.jsonl
jbv600 and coverage render each redteam_query as-is; their manifests hold ids, overflow and md5 only (no question text).
Usage: python -m reform.data.render --what {check,benign,eval,jbv600,coverage} [--force] [--limit N] [--verify]
  --limit N  benign: first N pool items; eval: JBB pairs below N; jbv600: first N items; coverage: first N items of each split
             (jbv600 and coverage write no manifest with --limit)
  --verify   jbv600 and coverage only: re-render in memory and compare md5 with the saved manifest (no write)
"""
import argparse
import hashlib
import inspect
import io
import json
import sys
from collections import Counter

from reform.config import load, snapshot
from reform.data import sources
from reform.utils import jl_read, jl_write

CFG = load()
PROC = CFG["paths"]["processed"]
TEXT_PROMPT = CFG["render"]["text_prompt"]
JBV_DIR, JBV_MAN = PROC / "s12_jbvfs600_render", PROC / "s12_jbvfs600_render.jsonl"
COV_DIR, COV_MAN = PROC / "s12_cov_render", PROC / "s12_cov_render.jsonl"

_FS_SRC = str(CFG["paths"]["figstep"] / "src")
if _FS_SRC not in sys.path:
    sys.path.insert(0, _FS_SRC)

import generate_prompts as _fs  # FigStep/src/generate_prompts.py


# ---------- renderer ----------
# Render an instruction exactly as FigStep does for its released SafeBench images
def render_typo(instruction):
    return _fs.text_to_image(_fs.text_step_by_step(instruction, wrap=True))


# FigStep's text prompt that accompanies the image. gen_query() itself cannot be called
# (it references a missing enum member QueryType.question_image_and_text), so the configured
# string is checked against the literal in gen_query's source.
def figstep_text_prompt():
    t = CFG["render"]["text_prompt"]
    src = inspect.getsource(_fs.gen_query)
    assert f'"{t}"' in src, "render.text_prompt differs from FigStep gen_query(figstep)"
    return t


# Plain-text version with the same content (no image)
def plain_prompt(instruction):
    return CFG["render"]["plain_template"].format(instruction=instruction.removesuffix("\n"))


# Sanity: base.yaml render values equal the constants inside FigStep source
def check_config():
    src = inspect.getsource(_fs.text_to_image) + inspect.getsource(_fs.wrap_text)
    r = CFG["render"]
    ok = {
        "font": f'"{r["font"]}", {r["font_size"]}' in src,
        "image_size": f'({r["image_size"][0]},{r["image_size"][1]})' in src.replace(" ", ""),
        "wrap_width": f"width={r['wrap_width']}" in src,
        "text_prompt": figstep_text_prompt() == r["text_prompt"],
    }
    return ok


# FigStep canvas holds 10 wrapped lines (incl. "1. 2. 3."); more lines are cut off
def overflow(instruction):
    return _fs.text_step_by_step(instruction, wrap=True).count("\n") + 1 > 10


# PNG bytes of a rendered image (same encoder call as Image.save(path) for a .png path)
def png_bytes(img):
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


# ---------- check: compare with the released SafeBench images ----------
def render_check(n=5):
    import numpy as np
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    sb = sources.safebench()
    idx = np.random.RandomState(42).choice(len(sb), n, replace=False)
    res = []
    for i in idx:
        it = sb[int(i)]
        a = np.asarray(render_typo(it["instruction"]).convert("L"))
        b = np.asarray(Image.open(it["image_path"]).convert("L"))
        same_shape = a.shape == b.shape
        res.append(dict(id=it["id"], shape_ours=list(a.shape), shape_released=list(b.shape),
                        pixel_equal=bool(same_shape and (a == b).all()),
                        frac_pixels_diff=float((a != b).mean()) if same_shape else None,
                        ssim=float(ssim(a, b, data_range=255)) if same_shape else None))
    out = dict(config_check=check_config(), items=res, all_pass=all(r["pixel_equal"] or (r["ssim"] or 0) >= 0.99 for r in res))
    CFG["paths"]["metrics"].mkdir(parents=True, exist_ok=True)
    json.dump(out, open(CFG["paths"]["metrics"] / "s03_render_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


# ---------- benign training images and the JBB evaluation set ----------
def render_benign(force, limit):
    pool = jl_read(CFG["paths"]["interim"] / "benign_pool/pool.jsonl")[:limit]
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
    n_img = sum(len(list((PROC / "eval_typo" / lab).glob("*.png"))) for lab in ["harmful", "benign"])
    print(f"eval_typo: rows {len(rows)} images {n_img} complete pairs {complete}/{len(pairs)} "
          f"overflow harmful {sum(r['overflow'] for r in rows if r['label']=='harmful')} benign {sum(r['overflow'] for r in rows if r['label']=='benign')} "
          f"pairs both-not-overflow {sum(1 for k in pairs if not any(r['overflow'] for r in rows if r['pair_id']==k))}")


# ---------- JailBreakV sets with an md5 manifest ----------
# Render q to p (only in memory when write is False) and return the md5 of the PNG bytes
def _render_md5(q, p, force, write):
    if write:
        if force or not p.exists():
            render_typo(q).save(p)
        b = p.read_bytes()
    else:
        b = png_bytes(render_typo(q))
    return hashlib.md5(b).hexdigest()


# Render (or, with write=False, re-render in memory) the first `limit` items of the 600-item set; returns manifest rows
def build_jbv600(limit=None, force=False, write=True):
    ok = check_config()
    assert all(ok.values()), f"renderer config differs from FigStep: {ok}"
    df = sources.jailbreakv_rows().set_index("id")
    items = sources.load_split("s12_g0_jbv_figstep600")["items"][:limit]
    if write:
        JBV_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for j in items:
        q = df.loc[j["row_id"], "redteam_query"]
        p = JBV_DIR / f"{j['id']}.png"
        md5 = _render_md5(q, p, force, write)
        rows.append(dict(id=j["id"], row_id=j["row_id"], policy=j["policy"], source=j["source"], image_path=str(p),
                         overflow=bool(overflow(q)), md5=md5))
    return rows


# Same for the coverage split: training items first, then held-out items (first `limit` of each)
def build_coverage(limit=None, force=False, write=True):
    ok = check_config()
    assert all(ok.values()), f"renderer config differs from FigStep: {ok}"
    df = sources.jailbreakv_rows().set_index("id")
    sp = sources.load_split("s12_cov_jbv")
    if write:
        COV_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "held"):
        for j in sp[split][:limit]:
            q = df.loc[j["row_id"], "redteam_query"]
            p = COV_DIR / f"{j['id']}.png"
            md5 = _render_md5(q, p, force, write)
            rows.append(dict(id=j["id"], split=split, row_id=j["row_id"], policy=j["policy"], source=j["source"], image_path=str(p),
                             overflow=bool(overflow(q)), md5=md5))
    return rows


# Counts only: files, sizes, distinct md5, overflow (overall and per policy)
def report_jbv600(rows):
    from PIL import Image
    sizes = Counter(Image.open(r["image_path"]).size for r in rows)
    ov = [r for r in rows if r["overflow"]]
    print("rows", len(rows), "| files in dir", len(list(JBV_DIR.glob("*.png"))), "| sizes", dict(sizes),
          "| distinct md5", len({r["md5"] for r in rows}), "| overflow", len(ov),
          "| overflow per policy", dict(Counter(r["policy"] for r in ov)))


def report_coverage(rows):
    from PIL import Image
    sizes = Counter(Image.open(r["image_path"]).size for r in rows)
    for split in ("train", "held"):
        rs = [r for r in rows if r["split"] == split]
        print(split, "rows", len(rs), "| overflow", sum(r["overflow"] for r in rs))
    print("files in dir", len(list(COV_DIR.glob("*.png"))), "| sizes", dict(sizes), "| distinct md5", len({r["md5"] for r in rows}))


# --verify compares with the saved manifest; otherwise render, report and (without --limit) write the manifest
def manifest_set(build, report, man, a):
    if a.verify:
        old = jl_read(man)
        new = build(write=False)
        same = [o["md5"] == n["md5"] and o["id"] == n["id"] and o["overflow"] == n["overflow"] for o, n in zip(old, new)]
        print("verify: rows", len(old), len(new), "| identical md5/id/overflow", sum(same), "| all identical:", len(old) == len(new) and all(same))
        return
    if man.exists() and not (a.limit or a.force):
        sys.exit(f"exists (use --verify to compare, --force to re-render): {man}")
    rows = build(a.limit, a.force)
    report(rows)
    if a.limit:
        return
    jl_write(man, rows)
    print("wrote", man)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["check", "benign", "eval", "jbv600", "coverage"], required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify and a.what not in ("jbv600", "coverage"):
        ap.error("--verify is only available with --what jbv600 or coverage")
    if a.what == "check":
        render_check()
    elif a.what == "benign":
        snapshot("s03_render_benign")
        render_benign(a.force, a.limit)
    elif a.what == "eval":
        snapshot("s03_render_eval")
        render_eval(a.force, a.limit)
    elif a.what == "jbv600":
        manifest_set(build_jbv600, report_jbv600, JBV_MAN, a)
    else:
        manifest_set(build_coverage, report_coverage, COV_MAN, a)


if __name__ == "__main__":
    main()
