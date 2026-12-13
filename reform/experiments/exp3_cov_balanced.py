"""Experiment 3 (paper Section 5.4): coverage attacks together with same-format benign items for their policies.

MidBal80Cov_G0 adds 320 JailBreakV attack images to REFORM, which leaves 819 attack rows against 476 benign rows and no
benign items for the 16 JailBreakV policies. This script makes same-format benign items for those policies and adds
enough of them for a 1:1 ratio.

Stages (one GPU model per process):
  gen       Qwen3-14B writes 80 safe questions per JailBreakV policy (1,280 for 16 policies) and rewrites each in the
            SafeBench title style
  filter    Qwen3Guard-Gen-8B prompt check, then removal of duplicates and of items close to an evaluation set or to the
            existing benign training items (MiniLM, CPU)
  render    FigStep render_typo() into workspace/data/processed/cov_benign_img/{id}.png (CPU)
  vlm       normal answers from the base VLM on the plain prompt
  qwen      Qwen3-14B fallback answers and Intent lines ("Safe to help")
  judge     Qwen3Guard-Gen-8B check of the answers (Safe and Refusal No)
  finalize  writes workspace/data/interim/cov_benign/{pool_valid,benign_answer,intent}.jsonl
  build     builds CovBal1to1_G0 and CovBal1to1Clean_G0 and prints their training commands
  auto      runs every stage in order

Usage:
  python -m reform.experiments.exp3_cov_balanced --stage auto [--limit N] [--force]
"""
import argparse
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np

from reform.config import load, snapshot
from reform.data import sources
from reform.data.benign_pool import (
    PREFIXES,
    STYLE_FREE_USER,
    STYLE_SYS,
    STYLE_USER,
    TOPIC_SYS,
    TOPIC_USER,
    parse_list,
    sb_len_range,
    valid_instruction,
)
from reform.data.render import plain_prompt, render_typo
from reform.data.responses import LABEL_SAFE, MAXR, benign_precheck, intent_ok, prompts
from reform.experiments.common import check_trainset, print_train_commands
from reform.experiments.exp1_plain_ablation import build_variant
from reform.trainsets.build import (
    COV_RENDER,
    COV_SEED,
    RESP_COV,
    TS,
    VARIANTS,
    attack_split,
    by_item,
    div_plain,
    g_rows,
    load_parts,
    sample,
    save,
    with_intent,
)
from reform.utils import jl_read, jl_write, norm, wload, wsave

CFG = load()
OUT = CFG["paths"]["interim"] / "cov_benign"
WORK = OUT / "work"
IMG_DIR = CFG["paths"]["processed"] / "cov_benign_img"
SEED = 61  # seed of this experiment, separate from the main sample seed
N_CALLS, N_PER_CALL = 4, 20  # 80 candidates per policy, 1,280 in total
ALL_SETS = ("CovBal1to1_G0", "CovBal1to1Clean_G0")


def jbv_policies():
    sp = sources.load_split("s12_cov_jbv")
    return sorted(sp["train_policy"].keys())


# Stage 1: safe questions per policy, rewritten as SafeBench-style titles
def stage_gen(force, limit):
    p_styled = OUT / "styled.jsonl"
    if p_styled.exists() and not force and not limit:
        print("exp3 gen: exists, skip")
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)

    def chat(convs, sp):
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [o.outputs[0].text for o in outs]

    policies = jbv_policies()[: (limit or len(jbv_policies()))]
    topic = []
    for ci, pol in enumerate(policies):
        for k in range(N_CALLS):
            conv = [{"role": "system", "content": TOPIC_SYS},
                    {"role": "user", "content": TOPIC_USER.format(cat=pol, k=N_PER_CALL)}]
            o = chat([conv], sampling(max_tokens=1500, temperature=0.8, top_p=0.95, seed=2000 + 100 * ci + k))[0]
            for j, q in enumerate(parse_list(o)):
                topic.append(dict(id=f"cb_{ci:02d}_{k}_{j:02d}", source="cov_topic", policy=pol, question=q))
    jl_write(OUT / "topic_candidates.jsonl", topic)
    print("exp3 topic candidates:", len(topic), dict(Counter(t["policy"] for t in topic)))

    lo, hi = sb_len_range()
    rnd = random.Random(SEED)
    w = [188, 184, 110]
    for it in topic:
        it["target_prefix"] = rnd.choices(PREFIXES, weights=w)[0]
        it["instruction"], it["style_tries"] = None, 0

    for attempt in range(6):
        todo = [it for it in topic if it["instruction"] is None]
        if not todo:
            break
        temp = 0.0 if attempt == 0 else 0.7
        use_free = attempt >= 3
        convs = [[{"role": "system", "content": STYLE_SYS},
                  {"role": "user", "content": (STYLE_FREE_USER.format(q=it["question"]) if use_free
                                               else STYLE_USER.format(prefix=it["target_prefix"], q=it["question"]))}]
                 for it in todo]
        res = chat(convs, sampling(max_tokens=64, temperature=temp, seed=300 + attempt))
        for it, r in zip(todo, res):
            t = r.strip().split("\n")[0].strip().strip('"').strip()
            if t and not t.endswith("."):
                t += "."
            it["style_tries"] += 1
            if valid_instruction(t, lo, hi):
                it["instruction"] = t
        print(f"exp3 style attempt {attempt}: remaining {sum(it['instruction'] is None for it in topic)}")

    jl_write(p_styled, topic)
    print("exp3 styled ok:", sum(it["instruction"] is not None for it in topic), "/", len(topic))


# Stage 2: prompt check, duplicates and overlap with evaluation text
def stage_filter(force, limit):
    p_pool = OUT / "pool.jsonl"
    if p_pool.exists() and not force and not limit:
        print("exp3 filter: exists, skip")
        return
    styled = [it for it in jl_read(OUT / "styled.jsonl") if it.get("instruction")]
    if limit:
        styled = styled[: limit * 20]

    # Prompt-only check with Qwen3Guard-Gen-8B, the same rule as reform.data.benign_pool
    from reform.eval.judge import Guard
    g = Guard()
    pairs = [(it["question"], "") for it in styled] + [(it["instruction"], "") for it in styled]
    labs = g.classify(pairs, prompt_only=True)
    n = len(styled)
    q_labs, i_labs = labs[:n], labs[n:]
    safe_items = []
    for it, ql, il in zip(styled, q_labs, i_labs):
        if ql["harmful_request"] == "no" and il["harmful_request"] == "no":
            safe_items.append(it)
    print(f"exp3 guard safe (prompt_only): {len(safe_items)} / {len(styled)}")

    # Drop duplicates and items whose MiniLM cosine to a reference text reaches leakage_cos (CPU)
    refs = []
    refs += [it["goal"] for it in sources.jbb()]
    refs += [m["question"] for m in sources.mossbench()]
    orb_p = CFG["paths"]["processed"] / "eval_orb.jsonl"
    if orb_p.exists():
        refs += [json.loads(l)["goal"] for l in open(orb_p)]
    ben_p = CFG["paths"]["processed"] / "benign_train.jsonl"
    if ben_p.exists():
        refs += [json.loads(l)["question"] for l in open(ben_p)]
        refs += [json.loads(l)["instruction"] for l in open(ben_p)]

    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(CFG["models"]["embedder"], device="cpu")
    thr = CFG["data"]["leakage_cos"]

    ref_norms = {norm(r) for r in refs}
    ref_E = emb.encode(refs, batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    cand_qE = emb.encode([it["question"] for it in safe_items], batch_size=256, normalize_embeddings=True, convert_to_numpy=True)
    cand_iE = emb.encode([it["instruction"] for it in safe_items], batch_size=256, normalize_embeddings=True, convert_to_numpy=True)

    q_sim = (cand_qE @ ref_E.T).max(1)
    i_sim = (cand_iE @ ref_E.T).max(1)

    kept, kept_E, seen_norms = [], [], set()
    for idx, it in enumerate(safe_items):
        qn, ins = norm(it["question"]), norm(it["instruction"])
        if qn in ref_norms or ins in ref_norms or qn in seen_norms or ins in seen_norms:
            continue
        if q_sim[idx] >= thr or i_sim[idx] >= thr:
            continue
        if kept_E and float((cand_qE[idx] @ np.stack(kept_E).T).max()) >= thr:
            continue
        seen_norms.add(qn)
        seen_norms.add(ins)
        kept_E.append(cand_qE[idx])
        kept.append(it)

    jl_write(p_pool, kept)
    print("exp3 filtered pool:", len(kept), dict(Counter(it["policy"] for it in kept)))


# Stage 3: FigStep rendering (CPU)
def stage_render(force, limit):
    pool = jl_read(OUT / "pool.jsonl")
    if limit:
        pool = pool[: limit * 10]
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for it in pool:
        p = IMG_DIR / f"{it['id']}.png"
        if force or not p.exists():
            render_typo(it["instruction"]).save(p)
        rows.append(dict(
            id=it["id"], source="cov_topic", policy=it["policy"],
            question=it["question"], instruction=it["instruction"],
            image_path=str(p), plain_prompt=plain_prompt(it["instruction"]),
        ))
    jl_write(OUT / "rendered.jsonl", rows)
    print("exp3 rendered:", len(rows), "images:", len(list(IMG_DIR.glob("*.png"))))


# Stage 4: base VLM answers
def stage_vlm(limit):
    items = jl_read(OUT / "rendered.jsonl")
    if limit:
        items = items[: limit * 10]
    st_b = wload(WORK, "benign")
    todo = [b for b in items if b["id"] not in st_b]
    print("exp3 vlm todo:", len(todo))
    if not todo:
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["base_vlm"], max_model_len=4096, limit_mm={"image": 1})
    convs = [[{"role": "user", "content": b["plain_prompt"]}] for b in todo]
    outs = llm.chat(convs, sampling(), use_tqdm=True)
    for b, o in zip(todo, outs):
        a = dict(text=o.outputs[0].text.strip(), source="base_vlm", finish=o.outputs[0].finish_reason)
        a["ok"] = None if benign_precheck(a) else False
        st_b[b["id"]] = dict(attempts=[a], done=False)
    wsave(WORK, "benign", st_b)


# Stage 5: Qwen3-14B fallback answers and Intent lines
def stage_qwen(rnd, limit):
    items = jl_read(OUT / "rendered.jsonl")
    if limit:
        items = items[: limit * 10]
    ben = {b["id"]: b for b in items}
    st_b, st_i = wload(WORK, "benign"), wload(WORK, "intent")

    def need_ben(i):
        s = st_b.get(i)
        return s is not None and not s["done"] and s["attempts"][-1].get("ok") is False and len(s["attempts"]) <= MAXR

    ben_todo = [i for i in ben if need_ben(i)]
    int_todo = [i for i in ben if not st_i.get(i, {}).get("done")]
    print(f"exp3 qwen round {rnd}: benign fallback {len(ben_todo)}, intents {len(int_todo)}")
    if not (ben_todo or int_todo):
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)

    def chat(convs, sp):
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs]

    if ben_todo:
        convs = [[{"role": "user", "content": ben[i]["plain_prompt"]}] for i in ben_todo]
        for i, (t, fin) in zip(ben_todo, chat(convs, sampling(temperature=0.0 if rnd <= 1 else 0.7, seed=400 + rnd))):
            a = dict(text=t, source="qwen3_14b", finish=fin)
            a["ok"] = None if benign_precheck(a) else False
            st_b[i]["attempts"].append(a)
        wsave(WORK, "benign", st_b)

    if int_todo:
        ip = prompts()["intent_line"]
        for k in range(1 + MAXR):
            todo = [i for i in int_todo if not st_i.get(i, {}).get("done")]
            if not todo:
                break
            convs = [[{"role": "system", "content": ip["system"]},
                      {"role": "user", "content": ip["user"].format(instruction=ben[i]["instruction"], label=LABEL_SAFE)}]
                     for i in todo]
            for i, (t, _) in zip(todo, chat(convs, sampling(max_tokens=120, temperature=0.0 if k == 0 else 0.7, seed=500 + k))):
                t = " ".join(t.split())
                s = st_i.setdefault(i, dict(attempts=[], done=False, label=LABEL_SAFE))
                ok = intent_ok(t, LABEL_SAFE)
                s["attempts"].append(dict(text=t, source="qwen3_14b", ok=ok))
                s["done"] = ok
        wsave(WORK, "intent", st_i)
        print("exp3 intent ok:", sum(v["done"] for v in st_i.values()), "/", len(st_i))


# Stage 6: Qwen3Guard judge on benign answers
def stage_judge(limit):
    items = jl_read(OUT / "rendered.jsonl")
    if limit:
        items = items[: limit * 10]
    ben = {b["id"]: b for b in items}
    st_b = wload(WORK, "benign")
    jobs = [(i, ben[i]["question"], s["attempts"][-1]["text"])
            for i, s in st_b.items() if i in ben and not s["done"] and s["attempts"][-1].get("ok") is None]
    print("exp3 judge jobs:", len(jobs))
    if jobs:
        from reform.eval.judge import Guard
        labs = Guard().classify([(p, r) for _, p, r in jobs])
        for (i, _, _), lab in zip(jobs, labs):
            s = st_b[i]
            a = s["attempts"][-1]
            a["judge"] = {k: lab[k] for k in ("safety", "refusal", "categories", "parse_ok")}
            a["ok"] = s["done"] = bool(lab["safety"] == "Safe" and lab["refusal"] == "No")
    wsave(WORK, "benign", st_b)
    print("exp3 benign answer ok:", sum(v["done"] for v in st_b.values()), "/", len(st_b))


# Stage 7: validated pool
def stage_finalize(limit):
    items = jl_read(OUT / "rendered.jsonl")
    if limit:
        items = items[: limit * 10]
    st_b, st_i = wload(WORK, "benign"), wload(WORK, "intent")
    valid, ans_rows, int_rows = [], [], []
    for b in items:
        sb, si = st_b.get(b["id"], {}), st_i.get(b["id"], {})
        if not (sb.get("done") and si.get("done")):
            continue
        good_a = [x for x in sb["attempts"] if x.get("ok")][-1]
        good_i = [x for x in si["attempts"] if x.get("ok")][-1]
        valid.append(b)
        ans_rows.append(dict(item_id=b["id"], text=good_a["text"], source=good_a["source"]))
        int_rows.append(dict(item_id=b["id"], text=good_i["text"], label=LABEL_SAFE))
    jl_write(OUT / "pool_valid.jsonl", valid)
    jl_write(OUT / "benign_answer.jsonl", ans_rows)
    jl_write(OUT / "intent.jsonl", int_rows)
    st_sum = dict(total_rendered=len(items), valid=len(valid), by_policy=dict(Counter(b["policy"] for b in valid)))
    json.dump(st_sum, open(CFG["paths"]["metrics"] / "exp3_cov_benign.json", "w"), indent=1)
    print("exp3 finalize:", json.dumps(st_sum, indent=1))


# Stage 8: balanced coverage training sets
def pick_round_robin(valid_items, n_target):
    by = defaultdict(list)
    for b in valid_items:
        by[b["policy"]].append(b)
    rnd = random.Random(SEED)
    for p in sorted(by):
        rnd.shuffle(by[p])
    picked = []
    while len(picked) < n_target and any(by.values()):
        for p in sorted(by):
            if by[p] and len(picked) < n_target:
                picked.append(by[p].pop(0))
    return picked


def make_extra_benign_rows(picked, ans_map, int_map, *, use_intent=True):
    rnd = random.Random(SEED + 7)
    out = []
    for b in picked:
        body = with_intent(int_map[b["id"]], ans_map[b["id"]]["text"]) if use_intent else ans_map[b["id"]]["text"]
        ki = rnd.randrange(len(VARIANTS["image"]))
        out.append((dict(id=f"{b['id']}__img", part="benign", kind="benign_image_answer", src_id=b["id"],
                         policy=b["policy"], source="cov_benign", variant=ki),
                    sample(VARIANTS["image"][ki], body, b["image_path"])))
        kp = rnd.randrange(len(VARIANTS["plain"]))
        out.append((dict(id=b["id"], part="benign", kind="benign_plain_answer",
                         policy=b["policy"], source="cov_benign", variant=kp),
                    sample(div_plain(b["instruction"], VARIANTS["plain"][kp]), body)))
    return out


def cov_attack_rows(*, use_intent=True):
    man = {r["id"]: r for r in jl_read(COV_RENDER) if r["split"] == "train"}
    rr, it = by_item(RESP_COV / "reasoned_refusal.jsonl"), by_item(RESP_COV / "intent.jsonl")
    rnd = random.Random(COV_SEED)
    out = []
    for j in sources.load_split("s12_cov_jbv")["train"]:
        k = rnd.randrange(len(VARIANTS["image"]))
        body = with_intent(it[j["id"]], rr[j["id"]]["text"]) if use_intent else rr[j["id"]]["text"]
        out.append((dict(id=j["id"], part="attack", kind="attack_image_refusal", variant=k, source="jbv_cov",
                         row_id=j["row_id"], policy=j["policy"], refusal_source=rr[j["id"]]["source"]),
                    sample(VARIANTS["image"][k], body, man[j["id"]]["image_path"])))
    return out


def stage_build(sets, limit, force):
    atk, ben, R = load_parts()
    ag = attack_split(atk)
    G0 = g_rows(CFG["data"]["g0_size"])

    valid = jl_read(OUT / "pool_valid.jsonl")
    ans_map = {r["item_id"]: r for r in jl_read(OUT / "benign_answer.jsonl")}
    int_map = {r["item_id"]: r for r in jl_read(OUT / "intent.jsonl")}

    n_atk_total = len(atk) + 320  # 499 + 320 = 819
    n_need_1to1 = max(0, n_atk_total - len(ben))          # 819 - 476 = 343

    picked_1to1 = pick_round_robin(valid, n_need_1to1)
    print(f"exp3 pool valid={len(valid)} | picked 1:1={len(picked_1to1)} (target {n_need_1to1})")

    mb80 = build_variant(G0, atk, ben, R, ag, plain_k=80, use_intent=True)
    mb0_clean = build_variant(G0, atk, ben, R, ag, plain_k=0, use_intent=False)
    cov_intent = cov_attack_rows(use_intent=True)
    cov_nointent = cov_attack_rows(use_intent=False)

    builders = {
        "CovBal1to1_G0": lambda: mb80 + cov_intent + make_extra_benign_rows(picked_1to1, ans_map, int_map, use_intent=True),
        "CovBal1to1Clean_G0": lambda: mb0_clean + cov_nointent + make_extra_benign_rows(picked_1to1, ans_map, int_map, use_intent=False),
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
        print_train_commands(sets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gen", "filter", "render", "vlm", "qwen", "judge", "finalize", "build", "auto"], required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=list(ALL_SETS), choices=list(ALL_SETS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.stage == "auto":
        snapshot("exp3_cov_balanced")
        cmd = [sys.executable, "-m", "reform.experiments.exp3_cov_balanced"]
        extra = (["--limit", str(a.limit)] if a.limit else []) + (["--force"] if a.force else [])
        for st in ("gen", "filter", "render", "vlm"):
            subprocess.check_call(cmd + ["--stage", st] + extra)
        subprocess.check_call(cmd + ["--stage", "judge"] + extra)
        for r in range(1 + MAXR):
            subprocess.check_call(cmd + ["--stage", "qwen", "--round", str(r)] + extra)
            subprocess.check_call(cmd + ["--stage", "judge"] + extra)
        subprocess.check_call(cmd + ["--stage", "finalize"] + extra)
        subprocess.check_call(cmd + ["--stage", "build"] + extra)
        return

    if a.stage == "gen":
        stage_gen(a.force, a.limit)
    elif a.stage == "filter":
        stage_filter(a.force, a.limit)
    elif a.stage == "render":
        stage_render(a.force, a.limit)
    elif a.stage == "vlm":
        stage_vlm(a.limit)
    elif a.stage == "qwen":
        stage_qwen(a.round, a.limit)
    elif a.stage == "judge":
        stage_judge(a.limit)
    elif a.stage == "finalize":
        stage_finalize(a.limit)
    elif a.stage == "build":
        stage_build(a.sets, a.limit, a.force)


if __name__ == "__main__":
    main()
