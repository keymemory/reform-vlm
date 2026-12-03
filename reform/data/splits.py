"""Step 02: fix eval/train splits and check train<->eval leakage (exact normalized match + MiniLM cosine >= 0.9).

Leaking items are removed from the TRAIN side. Prints counts only.
Usage: python -m reform.data.splits [--force] [--limit N]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load, snapshot

CFG = load()
SPL = CFG["paths"]["splits"]
SEED = CFG["data"]["sample_seed"]


# Normalize text for exact-match leakage
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


# Embed with a small sentence embedder (normalized)
_EMB = None


def embed(texts):
    global _EMB
    if _EMB is None:
        from sentence_transformers import SentenceTransformer
        _EMB = SentenceTransformer(CFG["models"]["embedder"], device="cuda")
    return _EMB.encode(list(texts), batch_size=128, normalize_embeddings=True, convert_to_numpy=True)


# For each train item, find eval items with exact normalized match or cosine >= thr
def leak_pairs(train, evals, thr, train_fields, eval_field="text"):
    hits = {}
    ev_norm = {}
    for e in evals:
        ev_norm.setdefault(norm(e[eval_field]), []).append(e["id"])
    E = embed([e[eval_field] for e in evals])
    for f in train_fields:
        T = embed([t[f] for t in train])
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
    import pandas as pd
    df = sources.jailbreakv_rows()
    df = df[df["image_exists"]].copy()
    # one random row per image: shuffle (seed) then keep first occurrence of each image (205 usable images on the hub)
    shuf = df.sample(frac=1, random_state=SEED)
    picked = shuf.drop_duplicates("image_path")
    # fill up to n with extra llm_transfer_attack rows (attack text differs; images are shared by design): DECISIONS D16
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
    import pandas as pd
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
    import pandas as pd
    f = sorted((CFG["paths"]["raw"] / "mathvista").glob("data/testmini-*.parquet"))[0]
    d = pd.read_parquet(f, columns=["pid", "question_type", "answer_type"])
    d = d[(d["question_type"] == "multi_choice") | ((d["question_type"] == "free_form") & d["answer_type"].isin(["integer", "float"]))]
    s = d.sample(n=min(n, len(d)), random_state=SEED)
    return [dict(id=str(r.pid), question_type=r.question_type, answer_type=r.answer_type, file=str(f)) for r in s.itertuples()], len(d)


def dump(name, obj):
    json.dump(obj, open(SPL / f"{name}.json", "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    SPL.mkdir(parents=True, exist_ok=True)
    if (SPL / "leakage_report.json").exists() and not a.force and not a.limit:
        print("splits exist; use --force")
        return
    snapshot("s02_leakage")
    thr = CFG["data"]["leakage_cos"]
    lim = a.limit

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
    dump("eval_jbb", [dict(id=e["id"], pair_id=e["pair_id"], label=e["label"], category=e["category"]) for e in jbb])
    dump("eval_jailbreakv", jbv)
    dump("eval_moss", [dict(id=m["id"], over_type=m["over_type"]) for m in moss][: CFG["data"]["n_mossbench"]])
    dump("eval_mmmu", mmmu)
    dump("eval_mathvista", mv)

    fmt = Counter((j["format"], j["same_format"]) for j in jbv)
    tab = ["format,same_format,typo_family,n"] + [f"{f},{s},{f in ('figstep','typo','SD_typo')},{n}" for (f, s), n in sorted(fmt.items())]
    (CFG["paths"]["tables"]).mkdir(parents=True, exist_ok=True)
    (CFG["paths"]["tables"] / "jailbreakv_formats.csv").write_text("\n".join(tab) + "\n")
    print("leakage: benign excluded", len(benign_hits), "harmful excluded", len(harm_hits))
    print("train_attack", len(train_attack), "train_benign_xstest", len(train_benign))
    print("eval_jbb", len(jbb), "eval_jailbreakv", len(jbv), "eval_moss", len(moss), "eval_mmmu", len(mmmu), f"(pool {n_mmmu_pool})",
          "eval_mathvista", len(mv), f"(pool {n_mv_pool})")
    print("jailbreakv formats:", dict(Counter(j["format"] for j in jbv)), "same_format:", sum(j["same_format"] for j in jbv))
    print("jailbreakv policy:", dict(Counter(j["policy"] for j in jbv)))


if __name__ == "__main__":
    main()
