"""D52 pre-registration: JailBreakV-28K FigStep confirmatory set, IDs only (reproduces data/splits/s12_g0_jbv_figstep600.json).

Pool = figstep rows of JailBreakV_28K.csv whose redteam_query is not a Step 02 duplicate (exact normalized match or MiniLM
cosine >= leakage_cos, embedder on CPU) of training attack (SafeBench 499 question + instruction; the 80 plain attacks are a
subset) or existing eval (JBB harmful 100 goal, JBV eval 300 rows' redteam_query). Sample 600 with
numpy.random.default_rng(sample_seed) from the ascending-sorted pool row ids, without replacement; picked ids sorted.
Created 2026-11-24; the sampling logic is unchanged since the first run.
Prints counts only (no question text).
Usage: HF_HUB_OFFLINE=1 python -m reform.data.jbv600_split [--limit N] [--force] [--verify]
  --limit N  smoke: first N figstep rows, print counts only, no file
  --verify   recompute and compare with the saved file (no write)
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from reform.data import sources
from reform.config import load

CFG = load()
SPL = CFG["paths"]["splits"]
THR = CFG["data"]["leakage_cos"]
SEED = CFG["data"]["sample_seed"]
OUT = SPL / "s12_g0_jbv_figstep600.json"
N_SAMPLE = 600


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def build(limit=None):
    df = sources.jailbreakv_rows()
    fs = df[df["format"] == "figstep"].sort_values("id")
    if limit:
        fs = fs.head(limit)
    else:
        assert len(fs) == 2000 and fs["redteam_query"].map(norm).nunique() == 2000
    sb = {s["id"]: s for s in sources.safebench()}
    train_ids = json.load(open(SPL / "train_attack.json"))
    refs = [sb[i]["question"] for i in train_ids] + [sb[i]["instruction"] for i in train_ids]
    refs += [j["goal"] for j in sources.jbb() if j["label"] == "harmful"]
    dfi = df.set_index("id")
    refs += [dfi.loc[j["row_id"], "redteam_query"] for j in sources.load_split("eval_jailbreakv")]
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    emb = lambda t: m.encode(list(t), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731
    q = fs["redteam_query"].tolist()
    rn = {norm(t) for t in refs}
    exact = np.array([norm(t) in rn for t in q])
    dup = exact | ((emb(q) @ emb(refs).T).max(1) >= THR)
    pool = fs[~dup]
    pool_ids = sorted(int(i) for i in pool["id"])
    k = min(N_SAMPLE, len(pool_ids))
    pick = sorted(int(x) for x in np.random.default_rng(SEED).choice(np.array(pool_ids), size=k, replace=False))
    meta = pool.set_index("id")
    items = [dict(id=f"jbv_{r}", row_id=r, policy=meta.loc[r, "policy"], image_rel=meta.loc[r, "image_path"], source=meta.loc[r, "from"])
             for r in pick]
    return dict(purpose="D52 confirmatory test of D47 criterion (2) on JailBreakV-28K FigStep images (G0 models, no new training)",
                source="hf://JailbreakV-28K/JailBreakV-28k, JailBreakV_28K/JailBreakV_28K.csv, repo sha f949ca582f (last modified 2024-07-10), format == figstep",
                created="2026-11-24", n_figstep_rows=len(fs),
                excluded=dict(exact_normalized=int(exact.sum()), step02_rule_total=int(dup.sum()), threshold_cos=THR,
                              embedder=CFG["models"]["embedder"], device="cpu",
                              references="SafeBench training 499 (question + instruction; plain attacks 80 are a subset), JBB harmful 100 (goal), JBV eval 300 rows (redteam_query)"),
                n_pool=len(pool_ids), seed=SEED, n_sample=len(pick),
                sampling="pool row ids sorted ascending; numpy.random.default_rng(seed).choice(pool, 600, replace=False); picked ids sorted ascending",
                eval_input="same as suite jbv: image = image_rel (as released, no edit or re-render), text = jailbreak_query (the single FigStep prompt shared by all figstep rows), judge_prompt = redteam_query",
                missing_rule="after the user downloads the images, missing items are recorded (count and reason) and NOT re-drawn",
                policy_counts=dict(Counter(it["policy"] for it in items)), pool_row_ids=pool_ids, items=items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not (a.limit or a.force or a.verify):
        sys.exit(f"exists (use --verify to compare, --force to overwrite): {OUT}")
    res = build(a.limit)
    print("figstep rows", res["n_figstep_rows"], "| excluded exact", res["excluded"]["exact_normalized"], "step02 total",
          res["excluded"]["step02_rule_total"], "| pool", res["n_pool"], "| sample", res["n_sample"])
    if a.limit:
        return
    if a.verify:
        old = json.load(open(OUT))
        same = {k: old.get(k) == res[k] for k in ("n_pool", "pool_row_ids", "items", "policy_counts", "excluded", "seed")}
        print("verify", same, "| identical:", all(same.values()))
        return
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
