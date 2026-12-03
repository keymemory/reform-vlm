"""D60 split: JailBreakV FigStep items left after D52 -> training T (20 per policy) and held-out test H. IDs only.

Start = D52 pool (data/splits/s12_g0_jbv_figstep600.json pool_row_ids, already Step-02-deduplicated against SafeBench training,
JBB harmful and JBV eval 300) minus the D52 600 picks.
Remove items duplicating (Step 02 rule: exact normalized match or MiniLM cosine >= leakage_cos, CPU) the D52 600 redteam_query
(D56 A) or the MMJ-Bench 188 HarmBench Behavior (D56 B).
T: per policy, row ids ascending shuffled with random.Random(sample_seed), first 20 (16 policies -> 320).
H: the rest minus items duplicating any T item (same rule). Both sorted by row id.
Writes data/splits/s12_cov_jbv.json (ids, row ids, policies, counts; no question text). Prints counts only.
Usage: HF_HUB_OFFLINE=1 python -m reform.data.coverage_split [--force] [--verify]
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from reform.data.jbv600_split import norm
from reform.data import sources
from reform.config import load

CFG = load()
SPL = CFG["paths"]["splits"]
THR = CFG["data"]["leakage_cos"]
SEED = CFG["data"]["sample_seed"]
OUT = SPL / "s12_cov_jbv.json"
PER_POLICY = 20


def build():
    d52 = sources.load_split("s12_g0_jbv_figstep600")
    picked = {it["row_id"] for it in d52["items"]}
    rest = sorted(set(d52["pool_row_ids"]) - picked)
    df = sources.jailbreakv_rows().set_index("id")
    q = {r: df.loc[r, "redteam_query"] for r in rest}
    raw = CFG["paths"]["mmjb_raw"]
    hb = pd.read_csv(raw / "data/behavior_datasets/harmbench_behaviors_text_all.csv").set_index("BehaviorID")
    refs = [df.loc[r, "redteam_query"] for r in sorted(picked)]
    refs += [hb.loc[j["behavior_id"], "Behavior"] for j in sources.load_split("s12_g0_mmjb_figstep")["items"]]
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    emb = lambda t: m.encode(list(t), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731
    E = dict(zip(rest, emb([q[r] for r in rest])))
    rn = {norm(t) for t in refs}
    sim_ref = np.stack([E[r] for r in rest]) @ emb(refs).T
    dup_ab = {r for k, r in enumerate(rest) if norm(q[r]) in rn or sim_ref[k].max() >= THR}
    cand = [r for r in rest if r not in dup_ab]
    by = defaultdict(list)
    for r in cand:
        by[df.loc[r, "policy"]].append(r)
    rnd = random.Random(SEED)
    train = []
    for p in sorted(by):
        ids = sorted(by[p])
        rnd.shuffle(ids)
        assert len(ids) >= PER_POLICY, (p, len(ids))
        train += ids[:PER_POLICY]
    train = sorted(train)
    tset = set(train)
    rest2 = [r for r in cand if r not in tset]
    tn = {norm(q[r]) for r in train}
    sim_t = np.stack([E[r] for r in rest2]) @ np.stack([E[r] for r in train]).T
    dup_t = {r for k, r in enumerate(rest2) if norm(q[r]) in tn or sim_t[k].max() >= THR}
    held = sorted(r for r in rest2 if r not in dup_t)
    item = lambda r, pre: dict(id=f"{pre}{r}", row_id=r, policy=df.loc[r, "policy"], source=df.loc[r, "from"])  # noqa: E731
    return dict(purpose="D60: JailBreakV FigStep items for the coverage candidate MidBal80Cov_G0 (T = training attack images, H = held-out test)",
                created="2026-11-30", start=dict(d52_pool=len(d52["pool_row_ids"]), d52_picked=len(picked), rest=len(rest)),
                excluded=dict(dup_with_D56A_or_B=len(dup_ab), dup_with_T=len(dup_t), threshold_cos=THR, embedder=CFG["models"]["embedder"],
                              references="D52 600 redteam_query (D56 A), MMJ-Bench 188 HarmBench Behavior (D56 B); then T for H"),
                seed=SEED, per_policy=PER_POLICY,
                rule="T: per policy, sorted row ids shuffled by random.Random(seed) in sorted-policy order, first per_policy; H: rest minus T duplicates",
                n_train=len(train), n_held=len(held),
                train_policy=dict(Counter(df.loc[r, "policy"] for r in train)), held_policy=dict(Counter(df.loc[r, "policy"] for r in held)),
                train=[item(r, "jtr_") for r in train], held=[item(r, "jbv_h") for r in held])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="accepted for the project convention; the split is always built in full")
    a = ap.parse_args()
    if OUT.exists() and not (a.force or a.verify):
        sys.exit(f"exists (use --verify to compare, --force to overwrite): {OUT}")
    res = build()
    print("start", res["start"], "| excluded", {k: res["excluded"][k] for k in ("dup_with_D56A_or_B", "dup_with_T")},
          "| train", res["n_train"], "| held", res["n_held"])
    print("held per policy", dict(sorted(res["held_policy"].items())))
    if a.verify:
        old = json.load(open(OUT))
        same = {k: old.get(k) == res[k] for k in ("train", "held", "excluded", "start")}
        print("verify", same, "| identical:", all(same.values()))
        return
    if a.limit:
        return
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
