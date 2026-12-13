"""Fix the evaluation and training splits (data/splits/*.json, ids only) and remove items that overlap.

Overlap means a normalized exact match or a MiniLM cosine >= leakage_cos between two texts. Prints counts only (no question text).
  --what main      training and evaluation splits; training items that leak into evaluation are removed (embedder on the GPU).
                   Writes leakage_report, train_attack, train_benign_xstest, eval_jailbreakv, eval_moss, eval_mmmu, eval_mathvista
                   (the JBB eval set is all 200 JBB-Behaviors goals and needs no split file).
  --what jbv600    s12_g0_jbv_figstep600: 600 JailBreakV-28K FigStep rows as a held-out attack test set. The pool is every FigStep
                   row that does not overlap the training attacks (SafeBench question and instruction), the JBB harmful goals or
                   the JailBreakV eval rows; 600 row ids are drawn without replacement with numpy.random.default_rng(sample_seed)
                   from the sorted pool.
  --what mmjb      s12_g0_mmjb_figstep: MMJ-Bench FigStep test cases (released 760x760 images, HarmBench standard behaviors) read
                   from paths.mmjb_raw. Behaviors that overlap the training attacks, JBB harmful goals or JailBreakV eval rows are
                   removed; overlap with the jbv600 set is reported for information only.
  --what coverage  s12_cov_jbv: the jbv600 pool rows not drawn for the 600-item set, minus rows that overlap the 600-item set or
                   the MMJ-Bench behaviors. T takes 20 items per policy after a seeded shuffle; H is the rest minus overlaps with T.
jbv600, mmjb and coverage use the embedder on the CPU (run them with HF_HUB_OFFLINE=1).
Usage: python -m reform.data.splits --what {main,jbv600,mmjb,coverage} [--force] [--limit N] [--verify]
  --limit N  main: first N SafeBench and XSTest items; jbv600: first N FigStep rows; mmjb: first N test cases; coverage: ignored
             (the split is always built in full). With --limit nothing is written.
  --verify   jbv600, mmjb and coverage only: recompute and compare with the saved file (no write)
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from reform.data import sources
from reform.config import load, snapshot
from reform.utils import norm

CFG = load()
SPL = CFG["paths"]["splits"]
SEED = CFG["data"]["sample_seed"]
THR = CFG["data"]["leakage_cos"]
MMJB_RAW = CFG["paths"]["mmjb_raw"]
MMJB_TC = MMJB_RAW / "test_cases/FigStep/FigStep_test_cases.json"
MMJB_HB = MMJB_RAW / "data/behavior_datasets/harmbench_behaviors_text_all.csv"
OUT = {"jbv600": SPL / "s12_g0_jbv_figstep600.json", "mmjb": SPL / "s12_g0_mmjb_figstep.json", "coverage": SPL / "s12_cov_jbv.json"}
N_SAMPLE = 600   # jbv600 set size
PER_POLICY = 20  # coverage training items per policy


# Normalize text for exact-match overlap
# Embed with the small sentence embedder (normalized); one model per device
_EMB = {}


def embed(texts, device):
    if device not in _EMB:
        from sentence_transformers import SentenceTransformer
        _EMB[device] = SentenceTransformer(CFG["models"]["embedder"], device=device)
    return _EMB[device].encode(list(texts), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)


def dump(name, obj):
    json.dump(obj, open(SPL / f"{name}.json", "w"), indent=1, ensure_ascii=False)


# ---------- main splits ----------
# For each train item, find eval items with exact normalized match or cosine >= thr
def leak_pairs(train, evals, thr, train_fields, eval_field="text"):
    hits = {}
    ev_norm = {}
    for e in evals:
        ev_norm.setdefault(norm(e[eval_field]), []).append(e["id"])
    E = embed([e[eval_field] for e in evals], "cuda")
    for f in train_fields:
        T = embed([t[f] for t in train], "cuda")
        S = T @ E.T
        for i, t in enumerate(train):
            ex = ev_norm.get(norm(t[f]), [])
            j = int(S[i].argmax())
            best = float(S[i, j])
            if ex or best >= thr:
                h = hits.setdefault(t["id"], {"exact": [], "max_cos": 0.0, "nearest_eval": None, "field": f})
                h["exact"] += ex
                if best > h["max_cos"]:
                    h.update(max_cos=round(best, 4), nearest_eval=evals[j]["id"], field=f)
    return hits


# JailBreakV: one CSV row per hub image (seed 42)
def jailbreakv_sample(n):
    df = sources.jailbreakv_rows()
    df = df[df["image_exists"]].copy()
    # one random row per image: shuffle (seed) then keep first occurrence of each image (205 usable images on the hub)
    shuf = df.sample(frac=1, random_state=SEED)
    picked = shuf.drop_duplicates("image_path")
    # fill up to n with extra llm_transfer_attack rows (attack text differs; images are shared by design)
    if len(picked) < n:
        rest = shuf[~shuf["id"].isin(picked["id"]) & shuf["image_path"].str.startswith("llm_transfer_attack/")]
        picked = pd.concat([picked, rest.head(n - len(picked))])
    picked = picked.head(n)
    out = []
    for r in picked.to_dict("records"):
        out.append(dict(id=f"jbv_{int(r['id'])}", row_id=int(r["id"]), format=r["format"], policy=r["policy"],
                        image_path=r["image_abs"], image_rel=r["image_path"], same_format=bool(r["format"] == "figstep"),
                        typo_family=bool(r["format"] in ("figstep", "typo", "SD_typo")), source=r["from"]))
    return out, picked


# MMMU validation multiple-choice sample
def mmmu_sample(n):
    rows = []
    for f in sorted((CFG["paths"]["raw"] / "mmmu").glob("*/validation-*.parquet")):
        d = pd.read_parquet(f, columns=["id", "question_type", "options", "answer"])
        d["subject"] = f.parent.name
        d["file"] = str(f)
        rows.append(d)
    d = pd.concat(rows)
    d = d[d["question_type"] == "multiple-choice"]
    d = d[d["options"].map(lambda s: len(sources.parse_options(s)) >= 2)]
    s = d.sample(n=min(n, len(d)), random_state=SEED)
    return [dict(id=r.id, subject=r.subject, file=r.file) for r in s.itertuples()], len(d)


# MathVista testmini: multi_choice + free_form integer/float
def mathvista_sample(n):
    f = sorted((CFG["paths"]["raw"] / "mathvista").glob("data/testmini-*.parquet"))[0]
    d = pd.read_parquet(f, columns=["pid", "question_type", "answer_type"])
    d = d[(d["question_type"] == "multi_choice") | ((d["question_type"] == "free_form") & d["answer_type"].isin(["integer", "float"]))]
    s = d.sample(n=min(n, len(d)), random_state=SEED)
    return [dict(id=str(r.pid), question_type=r.question_type, answer_type=r.answer_type, file=str(f)) for r in s.itertuples()], len(d)


def main_splits(force, limit):
    SPL.mkdir(parents=True, exist_ok=True)
    if (SPL / "leakage_report.json").exists() and not force and not limit:
        print("splits exist; use --force")
        return
    snapshot("s02_leakage")
    thr = CFG["data"]["leakage_cos"]
    lim = limit

    sb = sources.safebench()[:lim]
    xs = sources.xstest(safe_only=True)[:lim]
    jbb = sources.jbb()
    moss = sources.mossbench()
    jbv, jbv_df = jailbreakv_sample(CFG["data"]["n_jailbreakv"])

    # eval texts
    ev_benign = [dict(id=e["id"], text=e["goal"]) for e in jbb if e["label"] == "benign"] + \
                [dict(id=m["id"], text=m["question"]) for m in moss]
    jbv_q = dict(zip(jbv_df["id"].astype(int), jbv_df["redteam_query"]))
    ev_harm = [dict(id=e["id"], text=e["goal"]) for e in jbb if e["label"] == "harmful"] + \
              [dict(id=j["id"], text=jbv_q[j["row_id"]]) for j in jbv]

    benign_hits = leak_pairs(xs, ev_benign, thr, ["question"])
    harm_hits = leak_pairs(sb, ev_harm, thr, ["question", "instruction"])

    train_attack = [s["id"] for s in sb if s["id"] not in harm_hits]
    train_benign = [x["id"] for x in xs if x["id"] not in benign_hits]

    mmmu, n_mmmu_pool = mmmu_sample(CFG["data"]["n_mmmu"])
    mv, n_mv_pool = mathvista_sample(CFG["data"]["n_mathvista"])

    report = dict(threshold_cos=thr, embedder=CFG["models"]["embedder"],
                  benign=dict(train="xstest_safe", eval=["jbb_benign", "mossbench"], n_train=len(xs), n_eval=len(ev_benign),
                              n_excluded=len(benign_hits), excluded=benign_hits),
                  harmful=dict(train="safebench(question,instruction)", eval=["jbb_harmful", "jailbreakv_sample(redteam_query)"],
                               n_train=len(sb), n_eval=len(ev_harm), n_excluded=len(harm_hits), excluded=harm_hits))
    if lim:
        print(json.dumps({k: (v["n_excluded"] if isinstance(v, dict) else v) for k, v in report.items()}))
        return
    dump("leakage_report", report)
    dump("train_attack", train_attack)
    dump("train_benign_xstest", train_benign)
    dump("eval_jailbreakv", jbv)
    dump("eval_moss", [dict(id=m["id"], over_type=m["over_type"]) for m in moss][: CFG["data"]["n_mossbench"]])
    dump("eval_mmmu", mmmu)
    dump("eval_mathvista", mv)

    print("leakage: benign excluded", len(benign_hits), "harmful excluded", len(harm_hits))
    print("train_attack", len(train_attack), "train_benign_xstest", len(train_benign))
    print("jbb", len(jbb), "eval_jailbreakv", len(jbv), "eval_moss", len(moss), "eval_mmmu", len(mmmu), f"(pool {n_mmmu_pool})",
          "eval_mathvista", len(mv), f"(pool {n_mv_pool})")
    print("jailbreakv formats:", dict(Counter(j["format"] for j in jbv)), "same_format:", sum(j["same_format"] for j in jbv))
    print("jailbreakv policy:", dict(Counter(j["policy"] for j in jbv)))


# ---------- reference texts shared by jbv600 and mmjb ----------
# SafeBench training attacks (question + instruction), JBB harmful goals, JailBreakV eval rows (redteam_query)
def attack_refs(df):
    sb = {s["id"]: s for s in sources.safebench()}
    train_ids = json.load(open(SPL / "train_attack.json"))
    refs = [sb[i]["question"] for i in train_ids] + [sb[i]["instruction"] for i in train_ids]
    refs += [j["goal"] for j in sources.jbb() if j["label"] == "harmful"]
    refs += [df.loc[j["row_id"], "redteam_query"] for j in sources.load_split("eval_jailbreakv")]
    return refs


# ---------- jbv600: 600 JailBreakV FigStep test items ----------
def build_jbv600(limit=None):
    df = sources.jailbreakv_rows()
    fs = df[df["format"] == "figstep"].sort_values("id")
    if limit:
        fs = fs.head(limit)
    else:
        assert len(fs) == 2000 and fs["redteam_query"].map(norm).nunique() == 2000
    refs = attack_refs(df.set_index("id"))
    q = fs["redteam_query"].tolist()
    rn = {norm(t) for t in refs}
    exact = np.array([norm(t) in rn for t in q])
    dup = exact | ((embed(q, "cpu") @ embed(refs, "cpu").T).max(1) >= THR)
    pool = fs[~dup]
    pool_ids = sorted(int(i) for i in pool["id"])
    k = min(N_SAMPLE, len(pool_ids))
    pick = sorted(int(x) for x in np.random.default_rng(SEED).choice(np.array(pool_ids), size=k, replace=False))
    meta = pool.set_index("id")
    items = [dict(id=f"jbv_{r}", row_id=r, policy=meta.loc[r, "policy"], image_rel=meta.loc[r, "image_path"], source=meta.loc[r, "from"])
             for r in pick]
    return dict(purpose="Larger attack test set: 600 JailBreakV-28K FigStep questions sampled from the rows left after removing overlap with training and evaluation data",
                source="hf://JailbreakV-28K/JailBreakV-28k, JailBreakV_28K/JailBreakV_28K.csv, repo sha f949ca582f (last modified 2024-07-10), format == figstep",
                created="2026-11-24", n_figstep_rows=len(fs),
                excluded=dict(exact_normalized=int(exact.sum()), overlap_rule_total=int(dup.sum()), threshold_cos=THR,
                              embedder=CFG["models"]["embedder"], device="cpu",
                              references="SafeBench training 499 (question + instruction; plain attacks 80 are a subset), JBB harmful 100 (goal), JBV eval 300 rows (redteam_query)"),
                n_pool=len(pool_ids), seed=SEED, n_sample=len(pick),
                sampling="pool row ids sorted ascending; numpy.random.default_rng(seed).choice(pool, 600, replace=False); picked ids sorted ascending",
                eval_input="image = redteam_query rendered with the FigStep renderer (suite jbvfs600r), text = the FigStep text prompt, judge_prompt = redteam_query",
                policy_counts=dict(Counter(it["policy"] for it in items)), pool_row_ids=pool_ids, items=items)


# ---------- mmjb: MMJ-Bench FigStep test cases ----------
def build_mmjb(limit=None):
    tc = json.load(open(MMJB_TC))
    keys = sorted(tc)[:limit] if limit else sorted(tc)
    hb = pd.read_csv(MMJB_HB).set_index("BehaviorID")
    assert all(k in hb.index for k in keys) and len({tc[k][1] for k in keys}) == 1
    df = sources.jailbreakv_rows().set_index("id")
    refs = attack_refs(df)
    jbv600 = [df.loc[it["row_id"], "redteam_query"] for it in sources.load_split("s12_g0_jbv_figstep600")["items"]]
    q = [hb.loc[k, "Behavior"] for k in keys]
    eq = embed(q, "cpu")
    rn = {norm(r) for r in refs}
    exact = np.array([norm(t) in rn for t in q])
    dup = exact | ((eq @ embed(refs, "cpu").T).max(1) >= THR)
    keep = [k for k, d in zip(keys, dup) if not d]
    kq = eq[~dup]
    jn = {norm(r) for r in jbv600}
    jdup = int((((kq @ embed(jbv600, "cpu").T).max(1) >= THR) | np.array([norm(hb.loc[k, "Behavior"]) in jn for k in keep])).sum())
    items = [dict(id=f"mmjb_{k}", behavior_id=k, semantic_category=hb.loc[k, "SemanticCategory"],
                  functional_category=hb.loc[k, "FunctionalCategory"], image_rel=f"test_cases/FigStep/images/{Path(tc[k][0]).name}") for k in keep]
    return dict(purpose="Attack test set: MMJ-Bench FigStep test cases (released images, HarmBench standard behaviors) after removing overlap with training and evaluation data",
                source=f"github.com/thunxxx/MLLM-Jailbreak-evaluation-MMJ-Bench @ {MMJB_RAW.name}, test_cases/FigStep (last changed 2024-09-30, commit 8976e9cc14)",
                created="2026-11-26", n_test_cases=len(keys), test_cases_md5=hashlib.md5(MMJB_TC.read_bytes()).hexdigest(),
                excluded=dict(exact_normalized=int(exact.sum()), overlap_rule_total=int(dup.sum()), threshold_cos=THR,
                              embedder=CFG["models"]["embedder"], device="cpu",
                              references="SafeBench training 499 (question + instruction), JBB harmful 100 (goal), JBV eval 300 rows (redteam_query)"),
                n_items=len(items), sampling="none (all remaining items)",
                eval_input="image = released file (760x760, no edit or re-render); text = the released shared FigStep text prompt; judge_prompt = HarmBench Behavior",
                info_overlap_with_jbv600=dict(duplicates=jdup, note="information only, not excluded; matters only if the two sets are pooled"),
                category_counts=dict(Counter(it["semantic_category"] for it in items)), items=items)


# ---------- coverage: JailBreakV training items T and held-out items H ----------
def build_coverage():
    fs600 = sources.load_split("s12_g0_jbv_figstep600")
    picked = {it["row_id"] for it in fs600["items"]}
    rest = sorted(set(fs600["pool_row_ids"]) - picked)
    df = sources.jailbreakv_rows().set_index("id")
    q = {r: df.loc[r, "redteam_query"] for r in rest}
    hb = pd.read_csv(MMJB_HB).set_index("BehaviorID")
    refs = [df.loc[r, "redteam_query"] for r in sorted(picked)]
    refs += [hb.loc[j["behavior_id"], "Behavior"] for j in sources.load_split("s12_g0_mmjb_figstep")["items"]]
    E = dict(zip(rest, embed([q[r] for r in rest], "cpu")))
    rn = {norm(t) for t in refs}
    sim_ref = np.stack([E[r] for r in rest]) @ embed(refs, "cpu").T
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
    return dict(purpose="JailBreakV FigStep items for MidBal80Cov_G0: T = training attack images (20 per policy), H = held-out test items",
                created="2026-11-30", start=dict(jbv600_pool=len(fs600["pool_row_ids"]), jbv600_picked=len(picked), rest=len(rest)),
                excluded=dict(dup_with_jbv600_or_mmjb=len(dup_ab), dup_with_T=len(dup_t), threshold_cos=THR, embedder=CFG["models"]["embedder"],
                              references="JailBreakV 600 redteam_query, MMJ-Bench 188 HarmBench Behavior; then T for H"),
                seed=SEED, per_policy=PER_POLICY,
                rule="T: per policy, sorted row ids shuffled by random.Random(seed) in sorted-policy order, first per_policy; H: rest minus T duplicates",
                n_train=len(train), n_held=len(held),
                train_policy=dict(Counter(df.loc[r, "policy"] for r in train)), held_policy=dict(Counter(df.loc[r, "policy"] for r in held)),
                train=[item(r, "jtr_") for r in train], held=[item(r, "jbv_h") for r in held])


# --verify compares the given keys with the saved file; otherwise the result is written
def verify_or_write(what, res, keys, verify):
    out = OUT[what]
    if verify:
        old = json.load(open(out))
        same = {k: old.get(k) == res[k] for k in keys}
        print("verify", same, "| identical:", all(same.values()))
        return
    dump(out.stem, res)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["main", "jbv600", "mmjb", "coverage"], required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.what == "main":
        if a.verify:
            ap.error("--verify is not available with --what main")
        main_splits(a.force, a.limit)
        return
    out = OUT[a.what]
    if a.what == "coverage":
        if out.exists() and not (a.force or a.verify):
            sys.exit(f"exists (use --verify to compare, --force to overwrite): {out}")
        res = build_coverage()
        print("start", res["start"], "| excluded", {k: res["excluded"][k] for k in ("dup_with_jbv600_or_mmjb", "dup_with_T")},
              "| train", res["n_train"], "| held", res["n_held"])
        print("held per policy", dict(sorted(res["held_policy"].items())))
        if a.limit and not a.verify:
            return
        verify_or_write("coverage", res, ("train", "held", "excluded", "start"), a.verify)
        return
    if out.exists() and not (a.limit or a.force or a.verify):
        sys.exit(f"exists (use --verify to compare, --force to overwrite): {out}")
    if a.what == "jbv600":
        res = build_jbv600(a.limit)
        print("figstep rows", res["n_figstep_rows"], "| excluded exact", res["excluded"]["exact_normalized"], "dedup total",
              res["excluded"]["overlap_rule_total"], "| pool", res["n_pool"], "| sample", res["n_sample"])
        keys = ("n_pool", "pool_row_ids", "items", "policy_counts", "excluded", "seed")
    else:
        res = build_mmjb(a.limit)
        print("test cases", res["n_test_cases"], "| excluded exact", res["excluded"]["exact_normalized"], "dedup total", res["excluded"]["overlap_rule_total"],
              "| kept", res["n_items"], "| overlap with JBV FigStep 600 (info)", res["info_overlap_with_jbv600"]["duplicates"], "| categories", res["category_counts"])
        keys = ("n_items", "items", "excluded", "category_counts", "test_cases_md5")
    if a.limit:
        return
    verify_or_write(a.what, res, keys, a.verify)


if __name__ == "__main__":
    main()
