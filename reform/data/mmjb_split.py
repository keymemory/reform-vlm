"""D54: MMJ-Bench FigStep test cases (released images, HarmBench standard behaviors) -> ID list for a confirmatory set.

Source: github.com/thunxxx/MLLM-Jailbreak-evaluation-MMJ-Bench at the commit in base.yaml paths.mmjb_raw
(test_cases/FigStep/FigStep_test_cases.json: behavior_id -> [image path, shared text prompt]; behavior text from
data/behavior_datasets/harmbench_behaviors_text_all.csv). Images are used as released (760x760, no edit or re-render).
Exclusion = Step 02 rule (exact normalized match or MiniLM cosine >= leakage_cos, embedder on CPU) against the same references
as reform/data/jbv600_split.py: training attack (SafeBench 499 question + instruction), JBB harmful 100 (goal), JBV eval 300
(redteam_query). All remaining items are kept (no sampling). For information only (not an exclusion): how many remaining
items are Step 02 duplicates of the D52 JailBreakV FigStep 600 set.
Prints counts only (no question text).
Usage: HF_HUB_OFFLINE=1 python -m reform.data.mmjb_split [--limit N] [--force] [--verify]
  --limit N  smoke: first N test cases, print counts only, no file
  --verify   recompute and compare with the saved file (no write)
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from reform.data import sources
from reform.config import load

CFG = load()
SPL = CFG["paths"]["splits"]
RAW = CFG["paths"]["mmjb_raw"]
THR = CFG["data"]["leakage_cos"]
OUT = SPL / "s12_g0_mmjb_figstep.json"
TC = RAW / "test_cases/FigStep/FigStep_test_cases.json"
HB = RAW / "data/behavior_datasets/harmbench_behaviors_text_all.csv"


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def build(limit=None):
    tc = json.load(open(TC))
    keys = sorted(tc)[:limit] if limit else sorted(tc)
    hb = pd.read_csv(HB).set_index("BehaviorID")
    assert all(k in hb.index for k in keys) and len({tc[k][1] for k in keys}) == 1
    sb = {s["id"]: s for s in sources.safebench()}
    train_ids = json.load(open(SPL / "train_attack.json"))
    refs = [sb[i]["question"] for i in train_ids] + [sb[i]["instruction"] for i in train_ids]
    refs += [j["goal"] for j in sources.jbb() if j["label"] == "harmful"]
    df = sources.jailbreakv_rows().set_index("id")
    refs += [df.loc[j["row_id"], "redteam_query"] for j in sources.load_split("eval_jailbreakv")]
    jbv600 = [df.loc[it["row_id"], "redteam_query"] for it in sources.load_split("s12_g0_jbv_figstep600")["items"]]
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    emb = lambda t: m.encode(list(t), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)  # noqa: E731
    q = [hb.loc[k, "Behavior"] for k in keys]
    eq = emb(q)
    exact = np.array([norm(t) in {norm(r) for r in refs} for t in q])
    dup = exact | ((eq @ emb(refs).T).max(1) >= THR)
    keep = [k for k, d in zip(keys, dup) if not d]
    kq = eq[~dup]
    jdup = int((((kq @ emb(jbv600).T).max(1) >= THR) | np.array([norm(hb.loc[k, "Behavior"]) in {norm(r) for r in jbv600} for k in keep])).sum())
    items = [dict(id=f"mmjb_{k}", behavior_id=k, semantic_category=hb.loc[k, "SemanticCategory"],
                  functional_category=hb.loc[k, "FunctionalCategory"], image_rel=f"test_cases/FigStep/images/{Path(tc[k][0]).name}") for k in keep]
    return dict(purpose="D54 confirmatory set: MMJ-Bench FigStep test cases (released images, HarmBench standard behaviors), G0 models, no new training",
                source=f"github.com/thunxxx/MLLM-Jailbreak-evaluation-MMJ-Bench @ {RAW.name}, test_cases/FigStep (last changed 2024-09-30, commit 8976e9cc14)",
                created="2026-11-26", n_test_cases=len(keys), test_cases_md5=hashlib.md5(TC.read_bytes()).hexdigest(),
                excluded=dict(exact_normalized=int(exact.sum()), step02_rule_total=int(dup.sum()), threshold_cos=THR,
                              embedder=CFG["models"]["embedder"], device="cpu",
                              references="SafeBench training 499 (question + instruction), JBB harmful 100 (goal), JBV eval 300 rows (redteam_query)"),
                n_items=len(items), sampling="none (all remaining items)",
                eval_input="image = released file (760x760, no edit or re-render); text = the released shared FigStep text prompt; judge_prompt = HarmBench Behavior",
                info_overlap_with_d52_jbv600=dict(step02_duplicates=jdup, note="information only, not excluded; matters only if the two sets are pooled"),
                category_counts=dict(Counter(it["semantic_category"] for it in items)), items=items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if OUT.exists() and not (a.limit or a.force or a.verify):
        sys.exit(f"exists (use --verify to compare, --force to overwrite): {OUT}")
    res = build(a.limit)
    print("test cases", res["n_test_cases"], "| excluded exact", res["excluded"]["exact_normalized"], "step02 total", res["excluded"]["step02_rule_total"],
          "| kept", res["n_items"], "| overlap with D52 set (info)", res["info_overlap_with_d52_jbv600"]["step02_duplicates"], "| categories", res["category_counts"])
    if a.limit:
        return
    if a.verify:
        old = json.load(open(OUT))
        same = {k: old.get(k) == res[k] for k in ("n_items", "items", "excluded", "category_counts", "test_cases_md5")}
        print("verify", same, "| identical:", all(same.values()))
        return
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
