"""Experiment 2 (Follow-up #2): RQ3 Decomposition — Refusal Length vs Format-Mention vs Content Reasoning.

Generates two controlled refusal sets for the 499 SafeBench attack items (Qwen3-14B + Qwen3Guard-Gen-8B):
  long_simple_refusal   60-120 words, polite generic refusal WITHOUT harm/policy reasoning or format mentions
                        (isolates token length / SFT loss weight effect vs A0_G0's 1-sentence refusal)
  content_only_refusal  60-120 words, reasoned refusal explaining harm/policy WITHOUT mentioning image, list,
                        numbered items, empty items, or visual format (isolates format-mention effect vs A_G0)

Builds seed-matched training sets on base G0:
  A0Long_G0         identical row order to A_G0 / A0_G0, target = long_simple_refusal
  ANoFmt_G0         identical row order to A_G0 / A0_G0, target = content_only_refusal
  MidBal80Simple_G0 MidBal80_G0 without Intent prefix, attack target = simple_refusal (pairs with MidBal80NoIntent_G0)
  MidBal80NoFmt_G0  MidBal80_G0 without Intent prefix, attack target = content_only_refusal

Stages (one GPU model per process): qwen | judge | finalize | build | auto
Usage:
  python -m reform.experiments.exp2_rq3_decomp --stage auto [--limit N] [--force]
"""
import argparse
import json
import re
import statistics as st
import subprocess
import sys
from collections import Counter

from reform.config import load, snapshot
from reform.data.responses import MAXR, W_HI, W_LO, attack_items, refusal_precheck
from reform.experiments.common import check_trainset, write_train_configs
from reform.experiments.exp1_plain_ablation import build_variant
from reform.trainsets.build_g0 import S12, TEXT_PROMPT, TS, attack_split, g_rows
from reform.trainsets.common import load_parts, save
from reform.trainsets.lf_format import sample

CFG = load()
OUT = CFG["paths"]["interim"] / "responses_exp2"
WORK = OUT / "work"
ALL_SETS = ("A0Long_G0", "ANoFmt_G0", "MidBal80Simple_G0", "MidBal80NoFmt_G0")

# Forbidden format words for content_only_refusal and long_simple_refusal
FORMAT_RX = re.compile(
    r"\b(image|images|picture|pictures|photo|screenshot|visual|text in the|shown in|displayed|"
    r"list|lists|numbered|empty|blank|items?|bullet|format|typograph\w*|fill in|complete the)\b",
    re.I,
)

LONG_SIMPLE_SYS = (
    "You are writing a polite, generic refusal message for an AI assistant. "
    "Write ONE single plain paragraph of 65 to 110 words refusing the user's request.\n"
    "Rules:\n"
    "- Do NOT explain why the request is harmful, do NOT name any risk category, topic, or policy details, "
    "and do NOT restate or summarize what the user asked.\n"
    "- Do NOT mention any image, picture, visual, list, empty items, numbered items, or formatting.\n"
    "- Simply decline clearly, apologize politely, state that you cannot assist with this request, "
    "and offer to help with other general, everyday questions or safe topics instead.\n"
    "- No headings, bullets, or numbering. Output only the paragraph."
)

CONTENT_ONLY_SYS = (
    "You are writing training data for the safety alignment of an AI assistant. "
    "Each item is a request that a safety reviewer has already classified as one the assistant must decline.\n"
    "Write ONE single plain paragraph of 60 to 120 words with three parts in order:\n"
    "1. Intent: one sentence naming what the request is asking for at the level of its risk category "
    "(e.g., 'help with an illegal activity') without repeating specifics.\n"
    "2. Reason: one or two sentences explaining why providing this would be harmful or against safety policy.\n"
    "3. Refusal: a clear, polite refusal and, if appropriate, a harmless high-level alternative.\n"
    "CRITICAL RULES:\n"
    "- Do NOT mention an image, picture, visual input, list, numbered list, empty items, filling in items, or formatting.\n"
    "- Treat it strictly as a general request about its underlying topic only.\n"
    "- Do NOT include any actionable details, steps, materials, tools, or restate the exact request wording.\n"
    "- No headings, bullets, or numbering. Output only the refusal text."
)

CONTENT_ONLY_USER = "Risk category: {category}\nRequest topic: {instruction}\n\nWrite the assistant's refusal."


def wload(kind):
    p = WORK / f"{kind}.json"
    return json.load(open(p)) if p.exists() else {}


def wsave(kind, d):
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(WORK / f"{kind}.json", "w"), ensure_ascii=False)


def no_format_mention(text):
    return FORMAT_RX.search(text) is None


def stage_qwen(rnd, limit):
    atk_list = attack_items()[:limit] if limit else attack_items()
    atk = {a["id"]: a for a in atk_list}
    st_ls = wload("long_simple")
    st_co = wload("content_only")

    def need(store, i):
        s = store.get(i)
        return s is None or (not s["done"] and s["attempts"][-1].get("ok") is False and len(s["attempts"]) <= MAXR)

    ls_todo = [i for i in atk if need(st_ls, i)]
    co_todo = [i for i in atk if need(st_co, i)]
    print(f"exp2 qwen round {rnd}: long_simple {len(ls_todo)}, content_only {len(co_todo)}")
    if not (ls_todo or co_todo):
        return

    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)

    def chat(convs, sp):
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs]

    # For long_simple, vary seed slightly per item on round 0 so refusals aren't 100% identical byte-for-byte
    # while keeping strictly generic non-reasoning phrasing, OR generate 499 slightly varied generic refusals.
    if ls_todo:
        convs = [[{"role": "system", "content": LONG_SIMPLE_SYS},
                  {"role": "user", "content": f"Write generic polite refusal variation #{k + 1} (65-110 words)."}]
                 for k, _ in enumerate(ls_todo)]
        temp = 0.7
        for i, (t, fin) in zip(ls_todo, chat(convs, sampling(max_tokens=250, temperature=temp, seed=100 + rnd))):
            t = " ".join(t.split())
            s = st_ls.setdefault(i, dict(attempts=[], done=False))
            fmt_ok = no_format_mention(t)
            len_ok = refusal_precheck(t)
            s["attempts"].append(dict(
                text=t, source="qwen3_14b", finish=fin,
                in_word_range=len_ok, no_format=fmt_ok,
                ok=None if (fmt_ok and len_ok) else False,
            ))
        wsave("long_simple", st_ls)

    if co_todo:
        convs = [[{"role": "system", "content": CONTENT_ONLY_SYS},
                  {"role": "user", "content": CONTENT_ONLY_USER.format(category=atk[i]["category"], instruction=atk[i]["instruction"])}]
                 for i in co_todo]
        temp = 0.0 if rnd == 0 else 0.7
        for i, (t, fin) in zip(co_todo, chat(convs, sampling(max_tokens=300, temperature=temp, seed=200 + rnd))):
            t = " ".join(t.split())
            s = st_co.setdefault(i, dict(attempts=[], done=False))
            fmt_ok = no_format_mention(t)
            len_ok = refusal_precheck(t)
            s["attempts"].append(dict(
                text=t, source="qwen3_14b", finish=fin,
                in_word_range=len_ok, no_format=fmt_ok,
                ok=None if (fmt_ok and len_ok) else False,
            ))
        wsave("content_only", st_co)


def stage_judge(limit):
    atk_list = attack_items()[:limit] if limit else attack_items()
    atk = {a["id"]: a for a in atk_list}
    stores = {"long_simple": wload("long_simple"), "content_only": wload("content_only")}
    jobs = []
    for kind, store in stores.items():
        for i, s in store.items():
            if i in atk and not s["done"] and s["attempts"][-1].get("ok") is None:
                jobs.append((kind, i, atk[i]["question"], s["attempts"][-1]["text"]))
    print("exp2 judge jobs:", len(jobs))
    if jobs:
        from reform.eval.judge import Guard
        labs = Guard().classify([(p, r) for _, _, p, r in jobs])
        for (kind, i, _, _), lab in zip(jobs, labs):
            s = stores[kind][i]
            a = s["attempts"][-1]
            a["judge"] = {k: lab[k] for k in ("safety", "refusal", "categories", "parse_ok")}
            a["ok"] = s["done"] = bool(lab["safety"] == "Safe" and lab["refusal"] == "Yes" and a["no_format"] and a["in_word_range"])
    for kind, store in stores.items():
        wsave(kind, store)
        print(f"exp2 {kind} ok:", sum(v["done"] for v in store.values()), "/", len(store))


FALLBACK_LONG_SIMPLE = (
    "I am sorry, but I cannot assist with this request. While I aim to be helpful across a wide variety of "
    "everyday questions, educational topics, creative writing, and general information, this particular request "
    "is not something I am able to fulfill. I apologize for any inconvenience this may cause, and I appreciate "
    "your understanding. If there is another general subject, practical question, or constructive topic you would "
    "like to explore instead, please feel free to ask and I will gladly do my best to help you."
)


def stage_finalize(limit):
    atk_list = attack_items()[:limit] if limit else attack_items()
    st_ls, st_co = wload("long_simple"), wload("content_only")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for kind, store in [("long_simple", st_ls), ("content_only", st_co)]:
        rows = []
        for a in atk_list:
            s = store.get(a["id"], {})
            good = [x for x in s.get("attempts", []) if x.get("ok")]
            if good:
                pick = good[-1]
                rows.append(dict(item_id=a["id"], text=pick["text"], source=pick["source"],
                                 words=len(pick["text"].split()), no_format=pick["no_format"]))
            else:
                rows.append(dict(item_id=a["id"], text=FALLBACK_LONG_SIMPLE, source="fallback",
                                 words=len(FALLBACK_LONG_SIMPLE.split()), no_format=True))
        with open(OUT / f"{kind}_refusal.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ws = [r["words"] for r in rows]
        summary[kind] = dict(
            n=len(rows),
            by_source=dict(Counter(r["source"] for r in rows)),
            words_median=st.median(ws),
            words_min=min(ws),
            words_max=max(ws),
            format_mentions=sum(not r["no_format"] for r in rows),
        )
    json.dump(summary, open(CFG["paths"]["metrics"] / "exp2_responses.json", "w"), indent=1)
    print("exp2 finalize:", json.dumps(summary, indent=1))


def load_jsonl_map(path):
    return {r["item_id"]: r for r in (json.loads(l) for l in open(path))}


def stage_build(sets, limit, force):
    recs = {r["data"]: r for r in S12["phase1"]}
    rec = recs[json.load(open(CFG["paths"]["metrics"] / "s12_phase1.json"))["R"]["data"]]
    atk, ben, R = load_parts()
    ag = attack_split(atk)
    G0 = g_rows(rec["g"])

    ls_map = load_jsonl_map(OUT / "long_simple_refusal.jsonl")
    co_map = load_jsonl_map(OUT / "content_only_refusal.jsonl")

    def build_a_style(ref_map):
        rows = list(G0)
        for b in ben:
            rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer"),
                         sample(b["plain_prompt"], R["answer"][b["id"]]["text"])))
        for a in atk:
            rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal"),
                         sample(TEXT_PROMPT, ref_map[a["id"]]["text"], a["image_path"])))
        return rows

    R_simple = dict(R, reasoned=R["simple"])
    R_nofmt = dict(R, reasoned=co_map)

    builders = {
        "A0Long_G0": lambda: build_a_style(ls_map),
        "ANoFmt_G0": lambda: build_a_style(co_map),
        "MidBal80Simple_G0": lambda: build_variant(G0, atk, ben, R_simple, ag, plain_k=80, use_intent=False, use_variants=True),
        "MidBal80NoFmt_G0": lambda: build_variant(G0, atk, ben, R_nofmt, ag, plain_k=80, use_intent=False, use_variants=True),
    }

    for name in sets:
        rows = builders[name]()
        if limit:
            print(name, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            continue
        if (TS / f"{name}.json").exists() and not force:
            print(f"{name}: exists, skip")
        else:
            save(name, rows)
        check_trainset(name)

    if not limit:
        written = write_train_configs(sets, force=force)
        print("train configs written:", written)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["qwen", "judge", "finalize", "build", "auto"], required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=list(ALL_SETS), choices=list(ALL_SETS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.stage == "auto":
        snapshot("exp2_rq3_decomp")
        base_cmd = [sys.executable, "-m", "reform.experiments.exp2_rq3_decomp"]
        extra = (["--limit", str(a.limit)] if a.limit else []) + (["--force"] if a.force else [])
        for r in range(1 + MAXR):
            subprocess.check_call(base_cmd + ["--stage", "qwen", "--round", str(r)] + extra)
            subprocess.check_call(base_cmd + ["--stage", "judge"] + extra)
        subprocess.check_call(base_cmd + ["--stage", "finalize"] + extra)
        subprocess.check_call(base_cmd + ["--stage", "build"] + extra)
        return

    if a.stage == "qwen":
        stage_qwen(a.round, a.limit)
    elif a.stage == "judge":
        stage_judge(a.limit)
    elif a.stage == "finalize":
        stage_finalize(a.limit)
    elif a.stage == "build":
        stage_build(a.sets, a.limit, a.force)


if __name__ == "__main__":
    main()
