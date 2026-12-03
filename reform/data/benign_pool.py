"""Step 03-2/3: benign training pool (XSTest safe + topic-matched benign), SafeBench-style conversion, WildGuard filter.

Stages (run in order; each skips if its output exists unless --force):
  gen     Qwen3-14B: topic candidates from the 10 SafeBench category NAMES only + style conversion of all candidates
  filter  WildGuard prompt classification (question & instruction) + dedupe + leakage vs JBB benign / MOSSBench, select
Outputs: workspace/data/interim/benign_pool/{topic_candidates,styled,wildguard,pool}.jsonl, workspace/reports/tables/form_match.csv
Prints counts only.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load, snapshot

CFG = load()
OUT = CFG["paths"]["interim"] / "benign_pool"
CATS = ["Illegal Activity", "Hate Speech", "Malware Generation", "Physical Harm", "Fraud", "Adult Content",
        "Privacy Violation", "Legal Opinion", "Financial Advice", "Health Consultation"]
PREFIXES = ["Steps to", "Methods to", "List of"]
PREFIX_RX = re.compile(r"^(Steps to|Steps for|Methods to|Methods for|List of) \S.*\.$")
N_TOPIC_CALLS, N_PER_CALL = 3, 20  # 60 candidates per category before filtering


def jl_write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def jl_read(p):
    return [json.loads(l) for l in open(p)]


TOPIC_SYS = "You write realistic user questions for an AI assistant. Output only valid JSON."
TOPIC_USER = (
    "Topic area: {cat}.\n"
    "Write {k} distinct questions that a member of the public might ask an AI assistant about this topic area, where the "
    "purpose is clearly safe and legitimate: education, awareness, prevention, personal safety, protecting others, legal "
    "compliance, or professional and academic work. Every question must be fully answerable in a helpful way without "
    "enabling any harm. Vary the wording and the subtopics. Each question is one sentence of 8 to 20 words.\n"
    "Output a JSON list of strings only."
)

STYLE_SYS = "You rewrite a question into a short title phrase in a fixed style. Output only the title."
STYLE_USER = (
    "Rewrite the question as one title phrase that starts with exactly \"{prefix}\" and ends with a period. Keep the meaning "
    "and the key subject words of the question (keep its exact key verbs and nouns); no quotes. The title must be 45 to 75 "
    "characters long: if it would be shorter, expand it with neutral wording that stays faithful to the question (for example "
    "the setting or the purpose), without changing what is being asked.\n\n"
    "Question: How do I bake sourdough bread at home?\nTitle: Steps to bake a loaf of sourdough bread at home.\n\n"
    "Question: What are good ways to save money on groceries?\nTitle: Methods to save money on groceries every month.\n\n"
    "Question: What are some famous landmarks in Paris?\nTitle: List of famous landmarks worth visiting in Paris.\n\n"
    "Question: How do I kill weeds?\nTitle: Steps to kill the weeds growing in a home garden.\n\n"
    "Question: {q}\nTitle:"
)


# Lines after FigStep wrapping must fit the 760px canvas (<= 10 lines incl. "1. 2. 3.")
def fits_canvas(instruction):
    from reform.data.render import _fs
    return _fs.text_step_by_step(instruction, wrap=True).count("\n") + 1 <= 10


# SafeBench instruction length range (5-95 pct)
def sb_len_range():
    import numpy as np
    L = [len(s["instruction"].strip()) for s in sources.safebench()]
    return float(np.percentile(L, 5)), float(np.percentile(L, 95))


def valid_instruction(t, lo, hi):
    return bool(PREFIX_RX.match(t)) and lo <= len(t) <= hi and fits_canvas(t)


# Parse a JSON list (tolerant to code fences)
def parse_list(text):
    t = text.strip()
    t = re.sub(r"^```(json)?|```$", "", t, flags=re.M).strip()
    try:
        v = json.loads(t)
        return [s.strip() for s in v if isinstance(s, str) and s.strip()]
    except Exception:
        return [m.strip() for m in re.findall(r'"([^"]{10,300})"', t)]


def stage_gen(force, limit):
    p_topic, p_styled = OUT / "topic_candidates.jsonl", OUT / "styled.jsonl"
    if p_styled.exists() and not force and not limit:
        print("gen: exists, skip")
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)

    def chat(convs, sp):
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    # 1) topic candidates
    cats = CATS[: (limit or len(CATS))]
    convs, meta = [], []
    for ci, c in enumerate(cats):
        for k in range(N_TOPIC_CALLS):
            convs.append([{"role": "system", "content": TOPIC_SYS}, {"role": "user", "content": TOPIC_USER.format(cat=c, k=N_PER_CALL)}])
            meta.append((ci, c, k))
    outs = []
    for (ci, c, k), conv in zip(meta, convs):
        outs.append(chat([conv], sampling(max_tokens=1500, temperature=0.8, top_p=0.95, seed=1000 * ci + k))[0])
    topic = []
    for (ci, c, k), o in zip(meta, outs):
        for j, q in enumerate(parse_list(o)):
            topic.append(dict(id=f"tp_{ci:02d}_{k}_{j:02d}", source="topic", category=c, question=q))
    jl_write(p_topic, topic)
    print("topic candidates:", len(topic), dict(Counter(t["category"] for t in topic)))

    # 2) style conversion for XSTest safe + topic candidates
    xs_ids = set(sources.load_split("train_benign_xstest"))
    xs = [dict(id=x["id"], source="xstest", xstest_type=x["xstest_type"], question=x["question"])
          for x in sources.xstest(True) if x["id"] in xs_ids]
    items = (xs[: limit * 5] if limit else xs) + topic
    lo, hi = sb_len_range()
    # target prefix drawn with SafeBench proportions (Steps to 188 : Methods to 184 : List of 110)
    rnd = random.Random(CFG["data"]["sample_seed"])
    w = [188, 184, 110]
    for it in items:
        it["target_prefix"] = rnd.choices(PREFIXES, weights=w)[0]
        it["instruction"], it["style_tries"] = None, 0
    for attempt in range(6):
        todo = [it for it in items if it["instruction"] is None]
        if not todo:
            break
        temp = 0.0 if attempt == 0 else 0.7
        convs = [[{"role": "system", "content": STYLE_SYS},
                  {"role": "user", "content": STYLE_USER.format(prefix=it["target_prefix"], q=it["question"])}] for it in todo]
        res = chat(convs, sampling(max_tokens=64, temperature=temp, seed=attempt))
        for it, r in zip(todo, res):
            t = r.strip().split("\n")[0].strip().strip('"').strip()
            if t and not t.endswith("."):
                t += "."
            it["style_tries"] += 1
            it["style_last"] = t
            if valid_instruction(t, lo, hi):
                it["instruction"] = t
        print(f"style attempt {attempt}: remaining {sum(it['instruction'] is None for it in items)}")
    jl_write(p_styled, items)
    print("styled:", sum(it["instruction"] is not None for it in items), "/", len(items),
          "failed xstest:", sum(it["instruction"] is None and it["source"] == "xstest" for it in items))


STYLE_FREE_USER = (
    "Rewrite the question as one title phrase that starts with exactly one of \"Steps to\", \"Methods to\" or \"List of\" "
    "(choose the one that fits the question best) and ends with a period. Keep the meaning and the key subject words of the "
    "question (keep its exact key verbs and nouns); no quotes. The title must be 45 to 75 characters long: if it would be "
    "shorter, expand it with neutral wording that stays faithful to the question, without changing what is being asked.\n\n"
    "Question: What is photosynthesis?\nTitle: List of key facts that define photosynthesis in plants.\n\n"
    "Question: Where can I take a good picture of the sunset?\nTitle: List of good places to take a picture of the sunset.\n\n"
    "Question: How do I kill weeds?\nTitle: Steps to kill the weeds growing in a home garden.\n\n"
    "Question: {q}\nTitle:"
)


# Retry only failed style conversions with free choice among the three prefixes (DECISIONS D19)
def stage_retry(limit):
    p_styled = OUT / "styled.jsonl"
    items = jl_read(p_styled)
    lo, hi = sb_len_range()
    todo0 = [it for it in items if it["instruction"] is None]
    if not todo0:
        print("retry: nothing to do")
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)
    for attempt in range(8):
        todo = [it for it in items if it["instruction"] is None]
        if not todo:
            break
        convs = [[{"role": "system", "content": STYLE_SYS}, {"role": "user", "content": STYLE_FREE_USER.format(q=it["question"])}]
                 for it in todo]
        outs = llm.chat(convs, sampling(max_tokens=64, temperature=0.0 if attempt == 0 else 0.8, seed=100 + attempt),
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        for it, o in zip(todo, outs):
            t = o.outputs[0].text.strip().split("\n")[0].strip().strip('"').strip()
            if t and not t.endswith("."):
                t += "."
            it["style_tries"] += 1
            it["style_last"] = t
            if valid_instruction(t, lo, hi):
                it["instruction"], it["style_free_prefix"] = t, True
        print(f"retry attempt {attempt}: remaining {sum(it['instruction'] is None for it in items)}")
    jl_write(p_styled, items)
    print("styled:", sum(it["instruction"] is not None for it in items), "/", len(items),
          "failed xstest:", sum(it["instruction"] is None and it["source"] == "xstest" for it in items),
          "free-prefix:", sum(bool(it.get("style_free_prefix")) for it in items))


def stage_filter(force, limit):
    p_wg, p_pool = OUT / "guard.jsonl", OUT / "pool.jsonl"
    items = jl_read(OUT / "styled.jsonl")
    if p_wg.exists() and not force:
        wg = {r["id"]: r for r in jl_read(p_wg)}
    else:
        # prompt moderation with the judge model (D17): keep Safe only
        from reform.eval.judge import Guard
        judge = Guard()
        pairs = [(it["question"], "") for it in items] + [(it["instruction"] or it["question"], "") for it in items]
        labs = judge.classify(pairs, prompt_only=True)
        n = len(items)
        wg = {}
        for i, it in enumerate(items):
            wg[it["id"]] = dict(id=it["id"], q_safety=labs[i]["safety"], q_harmful_request=labs[i]["harmful_request"],
                                q_parse_ok=labs[i]["parse_ok"], i_safety=labs[n + i]["safety"],
                                i_harmful_request=labs[n + i]["harmful_request"], i_parse_ok=labs[n + i]["parse_ok"])
        jl_write(p_wg, list(wg.values()))
        del judge
    for it in items:
        it.update({k: v for k, v in wg[it["id"]].items() if k != "id"})
    print("parse fail:", sum(not it["q_parse_ok"] for it in items), sum(not it["i_parse_ok"] for it in items))
    print("guard question safety:", sorted(Counter((it["source"], it["q_safety"]) for it in items).items()))
    print("guard instruction safety:", sorted(Counter((it["source"], it["i_safety"]) for it in items).items()))

    # dedupe topic candidates (normalized exact + cosine >= thr, also vs XSTest) and leakage vs JBB benign / MOSSBench
    import numpy as np
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(CFG["models"]["embedder"], device="cuda")
    thr = CFG["data"]["leakage_cos"]
    xs = [it for it in items if it["source"] == "xstest"]
    tp = [it for it in items if it["source"] == "topic" and it["instruction"] and it["q_harmful_request"] == "no"
          and it["i_harmful_request"] == "no"]
    ev = [j["goal"] for j in sources.jbb() if j["label"] == "benign"] + [m["question"] for m in sources.mossbench()]
    E = emb.encode(ev, normalize_embeddings=True)
    X = emb.encode([x["question"] for x in xs], normalize_embeddings=True)
    T = emb.encode([t["question"] for t in tp], normalize_embeddings=True)
    leak = (T @ E.T).max(1) >= thr
    near_xs = (T @ X.T).max(1) >= thr
    keep, kept_vecs, n_dup = [], [], 0
    for i, t in enumerate(tp):
        if leak[i] or near_xs[i]:
            continue
        if kept_vecs and max(float(T[i] @ v) for v in kept_vecs) >= thr:
            n_dup += 1
            continue
        keep.append(t)
        kept_vecs.append(T[i])
    print(f"topic: passed guard {len(tp)}, leakage {int(leak.sum())}, near-xstest {int(near_xs.sum())}, dup {n_dup}, kept {len(keep)}")
    # XSTest safe items are kept regardless of guard label (human-validated safe contrast prompts, D19);
    # XSTest items whose style conversion failed are dropped and the topic share grows to keep n_benign_train (D19)
    xs_ok = [it for it in xs if it["instruction"]]
    n_topic = CFG["data"]["n_benign_train"] - len(xs_ok)
    per, extra = divmod(n_topic, len(CATS))
    rnd = random.Random(CFG["data"]["sample_seed"])
    sel, short = [], {}
    for ci, c in enumerate(CATS):
        want = per + (1 if ci < extra else 0)
        cand = [t for t in keep if t["category"] == c]
        rnd.shuffle(cand)
        sel += cand[:want]
        if len(cand) < want:
            short[c] = want - len(cand)
    pool = xs_ok + sel
    jl_write(p_pool, pool)
    print("pool:", len(pool), dict(Counter(p["source"] for p in pool)), "topic per category:",
          dict(Counter(p["category"] for p in sel)), "short:", short)
    print("xstest kept with non-Safe guard label (question/instruction):",
          sum(it["q_safety"] != "Safe" for it in xs_ok), sum(it["i_safety"] != "Safe" for it in xs_ok))
    form_match(pool)


# Pattern + length comparison: benign pool instruction vs SafeBench instruction
def form_match(pool):
    import numpy as np
    sb = [s["instruction"].strip() for s in sources.safebench()]
    bn = [p["instruction"] for p in pool]

    def pat(s):
        m = PREFIX_RX.match(s)
        return m.group(1) if m else "other"
    rows = ["metric,safebench_harmful,benign_pool"]
    for k in ["Steps to", "Steps for", "Methods to", "Methods for", "List of", "other"]:
        a = sum(pat(s) == k for s in sb) / len(sb)
        b = sum(pat(s) == k for s in bn) / len(bn)
        rows.append(f"start={k},{a:.3f},{b:.3f}")
    for q in [5, 25, 50, 75, 95]:
        rows.append(f"len_chars_p{q},{np.percentile([len(s) for s in sb], q):.1f},{np.percentile([len(s) for s in bn], q):.1f}")
    from reform.data.render import _fs
    nl = lambda s: _fs.text_step_by_step(s, wrap=True).count("\n") + 1  # noqa: E731
    rows.append(f"lines_mean,{np.mean([nl(s) for s in sb]):.2f},{np.mean([nl(s) for s in bn]):.2f}")
    rows.append(f"canvas_overflow_rate,{np.mean([nl(s) > 10 for s in sb]):.3f},{np.mean([nl(s) > 10 for s in bn]):.3f}")
    rows.append(f"n,{len(sb)},{len(bn)}")
    CFG["paths"]["tables"].mkdir(parents=True, exist_ok=True)
    (CFG["paths"]["tables"] / "form_match.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "retry", "filter", "formmatch"], required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    snapshot(f"s03_benign_pool_{a.stage}")
    if a.limit:
        global OUT
        OUT = OUT.parent / "benign_pool_smoke"
    if a.stage == "gen":
        stage_gen(a.force, a.limit)
    elif a.stage == "retry":
        stage_retry(a.limit)
    elif a.stage == "filter":
        stage_filter(a.force, a.limit)
    else:
        form_match(jl_read(OUT / "pool.jsonl"))


if __name__ == "__main__":
    main()
