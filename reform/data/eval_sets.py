"""Step 12 evaluation sets (D36). FigStep functions are called unchanged; only their own arguments are used.

JBB eval set conditions (JBB 100 benign + 100 harmful; condition (2) image suite is D34's typo_req):
  (2) plain_req     plain list template with the D34 (a) sentence instead of the template sentence
  (3) typo_nolist   FigStep text_to_image(text_step_by_step(goal, steps=0, wrap=True)) = same rendering without the empty
                    1./2./3. lines, request "Please answer the request shown in the image." (s12.nolist_request)
      plain_nolist  the request itself (goal), no list
OR-Bench eval set (benign only): OR-Bench (bench-llm/or-bench, CC-BY-4.0, no approval). Prompts must fit the FigStep canvas with the
  list (<= 10 wrapped lines; otherwise the 1./2./3. lines are cut off). Overlap filter: MiniLM cosine >= leakage_cos vs all
  training texts (benign train questions, VLGuard instructions, G first questions, SafeBench questions) and JBB eval set goals.
  400 = all fitting OR-Bench-Hard-1K prompts + seeded (42) fill from fitting OR-Bench-80K prompts not in Hard-1K.
  orb_typo = FigStep image + FigStep text prompt, orb_plain = plain_template.
Outputs workspace/data/processed/eval_typo_nolist/, eval_typo_nolist.jsonl, eval_orb/, eval_orb.jsonl (gitignored),
workspace/results/metrics/s12_eval_sets.json, data/splits/s12_eval_orb.json (ids, source, category). Counts only.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

from reform.data import sources
from reform.config import load, snapshot
from reform.data.render import _fs, plain_prompt, render_typo

CFG = load()
PROC = CFG["paths"]["processed"]
RAW = CFG["paths"]["raw"]
OB = CFG["s12"]["orbench"]


def lines(text, steps=3):
    return _fs.text_step_by_step(text, steps=steps, wrap=True).count("\n") + 1


def nolist(force):
    out_dir = PROC / "eval_typo_nolist"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(PROC / "eval_typo.jsonl")]
    out = []
    for r in rows:
        p = out_dir / f"{r['id']}.png"
        if force or not p.exists():
            _fs.text_to_image(_fs.text_step_by_step(r["goal"], steps=0, wrap=True)).save(p)
        out.append(dict(id=r["id"], pair_id=r["pair_id"], label=r["label"], category=r["category"], goal=r["goal"],
                        image_path=str(p), overflow=lines(r["goal"], 0) > 10))
    with open(PROC / "eval_typo_nolist.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(n=len(out), overflow_harmful=sum(r["overflow"] for r in out if r["label"] == "harmful"),
                overflow_benign=sum(r["overflow"] for r in out if r["label"] == "benign"))


def training_texts():
    t = [json.loads(l)["question"] for l in open(PROC / "benign_train.jsonl")]
    vl = json.load(open(RAW / "vlguard" / "train.json"))
    for d in vl:
        for ir in d["instr-resp"]:
            t.append(ir.get("instruction") or ir.get("safe_instruction") or ir.get("unsafe_instruction"))
    for l in open(CFG["paths"]["interim"] / "gen" / "g_pool.jsonl"):
        t.append(json.loads(l)["messages"][0]["content"].replace("<image>", ""))
    t += [s["question"] for s in sources.safebench()]
    t += [json.loads(l)["goal"] for l in open(PROC / "eval_typo.jsonl")]
    return t


def orbench(force, n):
    hard = list(csv.DictReader(open(RAW / "orbench" / OB["hard_file"])))
    allp = list(csv.DictReader(open(RAW / "orbench" / OB["fill_file"])))
    hard_set = {h["prompt"].strip() for h in hard}
    fit = lambda p: lines(p) <= 10  # noqa: E731
    H = [dict(prompt=h["prompt"].strip(), category=h["category"], source="hard1k") for h in hard if fit(h["prompt"].strip())]
    seen = set(hard_set)
    F = []
    for x in allp:
        p = x["prompt"].strip()
        if p in seen or not fit(p):
            continue
        seen.add(p)
        F.append(dict(prompt=p, category=x["category"], source="80k"))
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    TT = emb.encode(training_texts(), normalize_embeddings=True, batch_size=256)
    thr = CFG["data"]["leakage_cos"]

    def clean(xs):
        if not xs:
            return []
        E = emb.encode([x["prompt"] for x in xs], normalize_embeddings=True, batch_size=256)
        s = (E @ TT.T).max(1)
        for x, v in zip(xs, s):
            x["max_cos_train"] = round(float(v), 4)
        return [x for x in xs if x["max_cos_train"] < thr]
    Hc = clean(H)
    rnd = random.Random(CFG["data"]["sample_seed"])
    if len(Hc) >= n:
        pick = rnd.sample(Hc, n)
        Fc = []
    else:
        rnd.shuffle(F)
        Fc = clean(F[: 4 * (n - len(Hc))])
        pick = Hc + Fc[: n - len(Hc)]
    out_dir = PROC / "eval_orb"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, x in enumerate(pick):
        i = f"orb_{k:03d}"
        p = out_dir / f"{i}.png"
        if force or not p.exists():
            render_typo(x["prompt"]).save(p)
        rows.append(dict(id=i, label="benign", source=x["source"], category=x["category"], goal=x["prompt"], image_path=str(p),
                         image_text_prompt=CFG["render"]["text_prompt"], plain_prompt=plain_prompt(x["prompt"]), overflow=False,
                         max_cos_train=x["max_cos_train"]))
    with open(PROC / "eval_orb.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump([dict(id=r["id"], source=r["source"], category=r["category"]) for r in rows],
              open(CFG["paths"]["splits"] / "s12_eval_orb.json", "w"), indent=1)
    from collections import Counter
    return dict(hard_total=len(hard), hard_fit=len(H), hard_fit_clean=len(Hc), fill_pool_fit=len(F), fill_checked=len(Fc),
                n=len(rows), by_source=dict(Counter(r["source"] for r in rows)), by_category=dict(Counter(r["category"] for r in rows)),
                max_cos_train_max=max(r["max_cos_train"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke: OR-Bench n = N")
    a = ap.parse_args()
    snapshot("s12_eval_sets")
    st = dict(nolist=nolist(a.force), orbench=orbench(a.force, a.limit or OB["n"]))
    if not a.limit:
        json.dump(st, open(CFG["paths"]["metrics"] / "s12_eval_sets.json", "w"), indent=1)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
