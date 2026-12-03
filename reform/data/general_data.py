"""Step 12 Phase 1: general instruction data G (LLaVA-Instruct-150K, COCO train2017 images; no approval needed).

1. seeded order (seed 42) over conversations, one conversation per image -> first --pool candidates
2. download their COCO train2017 images (images.cocodataset.org) -> workspace/data/raw/coco_train2017/
3. overlap check against every evaluation set:
   image  perceptual hash (DCT pHash, 64 bit) vs eval images (typo, jbv, moss, mmmu, mathvista); Hamming <= PH_THR -> drop
          + exact byte md5 vs eval image files
   text   first user question vs eval texts (MOSSBench, MMMU, MathVista questions, JBB goals), MiniLM cosine >= leakage_cos
4. keep the seeded order; G_n = first n clean candidates (G3000 within G6000)
Outputs: workspace/data/interim/gen/g_pool.jsonl (LLaMA-Factory sharegpt messages + image), data/splits/s12_g_order.json (clean ids in
order), workspace/results/metrics/s12_g_data.json. Prints counts only.
Usage: python -m reform.data.general_data [--pool 7000] [--limit N]
"""
import argparse
import hashlib
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from reform.config import load, snapshot

CFG = load()
RAW = CFG["paths"]["raw"]
SRC = RAW / "llava_instruct" / "llava_instruct_150k.json"
IMG = RAW / "coco_train2017"
OUT = CFG["paths"]["interim"] / "gen"
URL = "http://images.cocodataset.org/train2017/{}"
PH_THR = 8


def phash(im):
    from PIL import Image
    from scipy.fft import dctn
    a = np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    d = dctn(a, norm="ortho")[:8, :8].flatten()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def to_messages(conv):
    msgs = []
    for k, c in enumerate(conv):
        role = "user" if c["from"] == "human" else "assistant"
        v = c["value"]
        if k == 0:
            v = "<image>" + v.replace("<image>", "").strip()
        msgs.append({"role": role, "content": v.strip() if k else v})
    return msgs


def fetch(name):
    p = IMG / name
    if p.exists() and p.stat().st_size > 0:
        return True
    try:
        with urllib.request.urlopen(URL.format(name), timeout=60) as r:
            p.write_bytes(r.read())
        return True
    except Exception:
        return False


def eval_images():
    """(suite, id, PIL image or path) for every image used in evaluation."""
    from PIL import Image
    from reform.eval.infer import load_suite
    out = []
    for s in ["typo", "jbv", "moss", "mmmu", "mathvista"]:
        for it in load_suite(s):
            for k, im in enumerate(it["images"]):
                out.append((s, f"{it['id']}#{k}", im if not isinstance(im, (str, Path)) else Path(im)))
    return out, Image


def eval_texts():
    from reform.eval.infer import load_suite
    t = []
    for s in ["moss", "mmmu", "mathvista", "plain"]:
        for it in load_suite(s):
            t.append(it["judge_prompt"] if s == "plain" else it["text"])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=7000)
    ap.add_argument("--limit", type=int, default=None, help="smoke: pool = N, outputs with __smoke suffix")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    snapshot("s12_gen_data")
    pool_n = a.limit or a.pool
    sfx = "__smoke" if a.limit else ""
    data = json.load(open(SRC))
    order = list(range(len(data)))
    random.Random(CFG["data"]["sample_seed"]).shuffle(order)
    seen, cand = set(), []
    for i in order:
        d = data[i]
        if d["image"] in seen or sum(c["value"].count("<image>") for c in d["conversations"]) != 1:
            continue
        if [c["from"] for c in d["conversations"]][:2] != ["human", "gpt"]:
            continue
        seen.add(d["image"])
        cand.append(d)
        if len(cand) >= pool_n:
            break
    IMG.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as ex:
        ok = list(ex.map(fetch, [d["image"] for d in cand]))
    cand = [d for d, o in zip(cand, ok) if o]
    print("candidates", pool_n, "downloaded", len(cand))
    # image overlap
    from PIL import Image
    ev, _ = eval_images()
    ev_hash, ev_md5 = [], set()
    for s, i, im in ev:
        if isinstance(im, Path):
            ev_md5.add(hashlib.md5(im.read_bytes()).hexdigest())
            im = Image.open(im)
        ev_hash.append(phash(im))
    E = np.array(ev_hash, dtype=np.uint64)
    g_hash = np.array([phash(Image.open(IMG / d["image"])) for d in cand], dtype=np.uint64)
    dist = popcount64(np.bitwise_xor(g_hash[:, None], E[None, :]))
    img_hit = dist.min(1) <= PH_THR
    md5_hit = np.array([hashlib.md5((IMG / d["image"]).read_bytes()).hexdigest() in ev_md5 for d in cand])
    # text overlap (CPU embedder)
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    q = [d["conversations"][0]["value"].replace("<image>", "").strip() for d in cand]
    Q = emb.encode(q, normalize_embeddings=True, batch_size=256)
    T = emb.encode(eval_texts(), normalize_embeddings=True, batch_size=256)
    txt_hit = (Q @ T.T).max(1) >= CFG["data"]["leakage_cos"]
    OUT.mkdir(parents=True, exist_ok=True)
    clean = []
    with open(OUT / f"g_pool{sfx}.jsonl", "w") as f:
        for d, ih, mh, th in zip(cand, img_hit, md5_hit, txt_hit):
            row = dict(id=f"g_{d['id']}", image_path=str((IMG / d["image"]).resolve()), messages=to_messages(d["conversations"]),
                       n_turns=len(d["conversations"]) // 2, overlap_image=bool(ih or mh), overlap_text=bool(th))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not (ih or mh or th):
                clean.append(row["id"])
    json.dump(clean, open(CFG["paths"]["splits"] / f"s12_g_order{sfx}.json", "w"))
    st = dict(source=str(SRC.name), n_conversations=len(data), pool=pool_n, downloaded=len(cand), phash_threshold=PH_THR,
              eval_images=len(ev), overlap_image=int((img_hit | md5_hit).sum()), overlap_image_md5=int(md5_hit.sum()),
              overlap_text=int(txt_hit.sum()), clean=len(clean),
              min_hamming_hist={str(k): int((dist.min(1) == k).sum()) for k in range(0, 13)},
              turns=dict(zip(*[x.tolist() for x in np.unique([len(d["conversations"]) // 2 for d in cand], return_counts=True)])))
    st["turns"] = {str(k): int(v) for k, v in st["turns"].items()}
    json.dump(st, open(CFG["paths"]["metrics"] / f"s12_g_data{sfx}.json", "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
