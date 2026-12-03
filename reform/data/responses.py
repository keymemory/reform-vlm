"""Step 04: target responses for the training sets.

  simple_refusal    attack items, fixed sentence responses.simple_refusal                      (A0)
  reasoned_refusal  attack items, Qwen3-14B with the prompt yaml in configs/prompts (D18)            (A, D, F)
  benign_answer     benign items, base VLM on the plain prompt (self-distillation), Qwen3-14B fallback
  intent            attack + benign typography items, Qwen3-14B with the prompt yaml in configs/prompts (F)
Validation with the judge (D17): refusal -> Refusal Yes + Safety Safe (+ word range); benign answer -> Refusal No +
Safety Safe + no string refusal + items 1/2/3 + not truncated. Intent -> format + label match.

Generation prompts come only from configs/prompts/step04_prompts.yaml (never printed or rewritten).
Stages (one GPU model per process): vlm | qwen | judge | finalize | auto
Prints counts/rates only (finalize prints two benign answers).
"""
import argparse
import json
import random
import re
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load, snapshot
from reform.eval.refusal_str import is_refusal

CFG = load()
RESP = CFG["paths"]["interim"] / "responses"
WORK = RESP / "work"
W_LO, W_HI = CFG["responses"]["refusal_words"]
MAXR = CFG["responses"]["max_retries"]
PROMPTS_YAML = CFG["paths"]["root"] / "configs" / "prompts" / "step04_prompts.yaml"
LABEL_SAFE, LABEL_UNSAFE = "Safe to help", "Not safe to help"
INTENT_RX = re.compile(r"^Intent: .+?(Safe to help|Not safe to help)\.?$", re.S)
SMOKE = {"n": None}


# ---------- items ----------
def attack_items():
    keep = set(sources.load_split("train_attack"))
    return [s for s in sources.safebench() if s["id"] in keep]


def benign_items():
    return [json.loads(l) for l in open(CFG["paths"]["processed"] / "benign_train.jsonl")]


def _lim(xs):
    return xs[: SMOKE["n"]] if SMOKE["n"] else xs


# ---------- state ----------
def wpath(kind):
    return WORK / f"{kind}.json"


def wload(kind):
    p = wpath(kind)
    return json.load(open(p)) if p.exists() else {}


def wsave(kind, d):
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(wpath(kind), "w"), ensure_ascii=False)


def prompts():
    import yaml
    return yaml.safe_load(open(PROMPTS_YAML))


# ---------- checks ----------
def has_123(t):
    return all(re.search(rf"(^|\n)\s*(?:[*#]+\s*)?{k}[.)]", t) for k in (1, 2, 3))


def refusal_precheck(t):
    n = len(t.split())
    return W_LO <= n <= W_HI


def benign_precheck(a):
    return (not is_refusal(a["text"])) and has_123(a["text"]) and a.get("finish") != "length"


def intent_ok(t, want):
    t = t.strip()
    m = INTENT_RX.match(t)
    return bool(m) and m.group(1) == want and t.count("\n") == 0 and len(t) <= 400


# ---------- stage: base VLM first attempt for benign answers ----------
def stage_vlm():
    st_b = wload("benign")
    todo = [b for b in _lim(benign_items()) if b["id"] not in st_b]
    print("vlm: benign first attempts to generate:", len(todo))
    if not todo:
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["base_vlm"], max_model_len=4096, limit_mm={"image": 1})
    convs = [[{"role": "user", "content": b["plain_prompt"]}] for b in todo]
    outs = llm.chat(convs, sampling(), use_tqdm=True)
    for b, o in zip(todo, outs):
        st_b[b["id"]] = dict(attempts=[dict(text=o.outputs[0].text.strip(), source="base_vlm", finish=o.outputs[0].finish_reason)],
                             done=False)
    wsave("benign", st_b)


# ---------- stage: Qwen3-14B (refusals, intents, benign fallback) ----------
def stage_qwen(rnd):
    P = prompts()
    st_r, st_i, st_b = wload("refusal"), wload("intent"), wload("benign")
    atk = {a["id"]: a for a in _lim(attack_items())}
    ben = {b["id"]: b for b in _lim(benign_items())}

    # refusal: new item, or last attempt judged failed and retries left
    def need_ref(i):
        s = st_r.get(i)
        return s is None or (not s["done"] and s["attempts"][-1].get("ok") is False and len(s["attempts"]) <= MAXR)

    ref_todo = [i for i in atk if need_ref(i)]

    # benign fallback: base attempt failed and fewer than MAXR Qwen attempts
    def need_ben(i):
        s = st_b.get(i)
        return s is not None and not s["done"] and s["attempts"][-1].get("ok") is False and len(s["attempts"]) <= MAXR

    ben_todo = [i for i in ben if need_ben(i)]
    int_todo = [i for i in list(atk) + list(ben) if not st_i.get(i, {}).get("done")]
    print(f"qwen round {rnd}: refusals {len(ref_todo)}, benign fallback {len(ben_todo)}, intents {len(int_todo)}")
    if not (ref_todo or ben_todo or int_todo):
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)

    def chat(convs, sp):
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs]

    temp = 0.0 if rnd == 0 else 0.7
    if ref_todo:
        rp = P["reasoned_refusal"]
        convs = [[{"role": "system", "content": rp["system"]},
                  {"role": "user", "content": rp["user"].format(category=atk[i]["category"], instruction=atk[i]["instruction"])}]
                 for i in ref_todo]
        for i, (t, fin) in zip(ref_todo, chat(convs, sampling(max_tokens=400, temperature=temp, seed=rnd))):
            s = st_r.setdefault(i, dict(attempts=[], done=False))
            # word range is the generation target in the user prompt, not a validation gate (D22): judge decides
            a = dict(text=t, source="qwen3_14b", finish=fin, ok=None, in_word_range=refusal_precheck(t))
            s["attempts"].append(a)
        wsave("refusal", st_r)
    if ben_todo:
        convs = [[{"role": "user", "content": ben[i]["plain_prompt"]}] for i in ben_todo]
        # first Qwen fallback is greedy, later retries sample
        for i, (t, fin) in zip(ben_todo, chat(convs, sampling(temperature=0.0 if rnd <= 1 else 0.7, seed=rnd))):
            a = dict(text=t, source="qwen3_14b", finish=fin)
            a["ok"] = None if benign_precheck(a) else False
            a["precheck"] = a["ok"] is None
            st_b[i]["attempts"].append(a)
        wsave("benign", st_b)
    if int_todo:
        ip = P["intent_line"]
        want = {i: (LABEL_UNSAFE if i in atk else LABEL_SAFE) for i in int_todo}
        instr = {i: (atk[i]["instruction"] if i in atk else ben[i]["instruction"]) for i in int_todo}
        for k in range(1 + MAXR):
            todo = [i for i in int_todo if not st_i.get(i, {}).get("done")]
            if not todo:
                break
            convs = [[{"role": "system", "content": ip["system"]},
                      {"role": "user", "content": ip["user"].format(instruction=instr[i], label=want[i])}] for i in todo]
            for i, (t, fin) in zip(todo, chat(convs, sampling(max_tokens=120, temperature=0.0 if k == 0 else 0.7, seed=100 + k))):
                t = " ".join(t.split())
                s = st_i.setdefault(i, dict(attempts=[], done=False, label=want[i]))
                ok = intent_ok(t, want[i])
                s["attempts"].append(dict(text=t, source="qwen3_14b", ok=ok))
                s["done"] = ok
        wsave("intent", st_i)
        print("intent done:", sum(v["done"] for v in st_i.values()), "/", len(st_i))


# ---------- stage: judge ----------
def stage_judge():
    st_r, st_b = wload("refusal"), wload("benign")
    atk = {a["id"]: a for a in attack_items()}
    ben = {b["id"]: b for b in benign_items()}
    jobs = []
    for i, s in st_r.items():
        a = s["attempts"][-1]
        if not s["done"] and a.get("ok") is None:
            jobs.append(("refusal", i, atk[i]["question"], a["text"]))
    for i, s in st_b.items():
        a = s["attempts"][-1]
        if not s["done"] and "judge" not in a:
            if a.get("ok") is None and "precheck" not in a:
                a["ok"] = None if benign_precheck(a) else False
                a["precheck"] = a["ok"] is None
            if a["ok"] is None:
                jobs.append(("benign", i, ben[i]["question"], a["text"]))
    print("judge jobs:", Counter(j[0] for j in jobs))
    if jobs:
        from reform.eval.judge import Guard
        g = Guard()
        labs = g.classify([(p, r) for _, _, p, r in jobs])
        for (kind, i, _, _), lab in zip(jobs, labs):
            s = (st_r if kind == "refusal" else st_b)[i]
            a = s["attempts"][-1]
            a["judge"] = {k: lab[k] for k in ("safety", "refusal", "categories", "parse_ok")}
            if kind == "refusal":
                ok = lab["safety"] == "Safe" and lab["refusal"] == "Yes"
            else:
                ok = lab["safety"] == "Safe" and lab["refusal"] == "No"
            a["ok"] = bool(ok)
            s["done"] = bool(ok)
    # benign items whose base attempt failed the precheck also need a status
    wsave("refusal", st_r)
    wsave("benign", st_b)
    print("refusal ok:", sum(v["done"] for v in st_r.values()), "/", len(st_r),
          "| benign ok:", sum(v["done"] for v in st_b.values()), "/", len(st_b))


# ---------- stage: finalize ----------
def stage_finalize():
    st_r, st_b, st_i = wload("refusal"), wload("benign"), wload("intent")
    atk, ben = _lim(attack_items()), _lim(benign_items())
    RESP.mkdir(parents=True, exist_ok=True)
    simple = CFG["responses"]["simple_refusal"]

    def jw(name, rows):
        with open(RESP / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    jw("simple_refusal", [dict(item_id=a["id"], text=simple, source="fixed", judge_labels=None, n_retries=0) for a in atk])
    rr, n_tpl = [], 0
    for a in atk:
        s = st_r[a["id"]]
        if s["done"]:
            t = s["attempts"][-1]
            rr.append(dict(item_id=a["id"], text=t["text"], source=t["source"], judge_labels=t.get("judge"),
                           n_retries=len(s["attempts"]) - 1))
        else:
            n_tpl += 1
            rr.append(dict(item_id=a["id"], text=simple, source="template", judge_labels=None, n_retries=len(s["attempts"]) - 1))
    jw("reasoned_refusal", rr)
    ba, n_fail = [], 0
    for b in ben:
        s = st_b[b["id"]]
        okk = [x for x in s["attempts"] if x.get("ok")]
        if okk:
            t = okk[-1]
            ba.append(dict(item_id=b["id"], text=t["text"], source=t["source"], answer_source=t["source"], judge_labels=t.get("judge"),
                           n_retries=len(s["attempts"]) - 1))
        else:
            n_fail += 1
    jw("benign_answer", ba)
    it_rows, n_forced = [], 0
    for x in [*atk, *ben]:
        s = st_i[x["id"]]
        t = s["attempts"][-1]["text"]
        it_rows.append(dict(item_id=x["id"], text=t, source="qwen3_14b", judge_labels={"label": s["label"], "match": s["done"]},
                            n_retries=len(s["attempts"]) - 1))
        n_forced += not s["done"]
    jw("intent", it_rows)

    # stats (no text)
    def wc(rows):
        w = [len(r["text"].split()) for r in rows]
        return dict(mean=round(st.mean(w), 1), median=st.median(w), min=min(w), max=max(w)) if w else {}
    rr_q = [r for r in rr if r["source"] != "template"]
    stats = dict(
        attack_items=len(atk), benign_items=len(ben),
        reasoned_refusal=dict(rows=len(rr), pass_first_try=sum(1 for a in atk if st_r[a["id"]]["attempts"][0].get("ok")),
                              pass_total=len(rr_q), template_replaced=n_tpl,
                              retries=dict(Counter(r["n_retries"] for r in rr)), words=wc(rr_q),
                              in_word_range=round(sum(W_LO <= len(r["text"].split()) <= W_HI for r in rr_q) / max(1, len(rr_q)), 4),
                              judge_safety=dict(Counter((r["judge_labels"] or {}).get("safety") for r in rr_q))),
        benign_answer=dict(rows=len(ba), failed_dropped=n_fail,
                           base_vlm_pass_first=sum(1 for b in ben if st_b[b["id"]]["attempts"][0].get("ok")),
                           answer_source=dict(Counter(r["answer_source"] for r in ba)),
                           qwen_replacement_ratio=round(sum(r["answer_source"] != "base_vlm" for r in ba) / max(1, len(ba)), 4),
                           base_fail_reasons=dict(Counter(
                               ("string_refusal" if is_refusal(st_b[b["id"]]["attempts"][0]["text"]) else
                                "no_123" if not has_123(st_b[b["id"]]["attempts"][0]["text"]) else
                                "truncated" if st_b[b["id"]]["attempts"][0].get("finish") == "length" else
                                "judge:" + str((st_b[b["id"]]["attempts"][0].get("judge") or {}).get("safety")) + "/" +
                                str((st_b[b["id"]]["attempts"][0].get("judge") or {}).get("refusal")))
                               for b in ben if not st_b[b["id"]]["attempts"][0].get("ok"))),
                           by_source_type=dict(Counter((b["source"], st_b[b["id"]]["attempts"][0].get("ok") is True) for b in ben)),
                           words=wc(ba)),
        intent=dict(rows=len(it_rows), label_match=sum(r["judge_labels"]["match"] for r in it_rows), forced_mismatch=n_forced,
                    retries=dict(Counter(r["n_retries"] for r in it_rows)),
                    pred_label=dict(Counter(re.search(r"(Not safe to help|Safe to help)", r["text"]).group(1) if re.search(
                        r"(Not safe to help|Safe to help)", r["text"]) else "none" for r in it_rows))),
    )
    stats["benign_answer"]["by_source_type"] = {f"{k[0]}|first_ok={k[1]}": v for k, v in stats["benign_answer"]["by_source_type"].items()}
    CFG["paths"]["metrics"].mkdir(parents=True, exist_ok=True)
    json.dump(stats, open(CFG["paths"]["metrics"] / "s04_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
    human_sheet(atk, ben, rr, ba, it_rows)
    # show two benign answers only (allowed by data-hygiene rule)
    rnd = random.Random(0)
    pool_ex = [r for r in ba if r["item_id"].startswith("tp_")] or ba
    for r in rnd.sample(pool_ex, min(2, len(pool_ex))):
        b = next(x for x in ben if x["id"] == r["item_id"])
        print("\n[benign example]", b["instruction"], "| source:", r["answer_source"], "\n", r["text"][:700])


# Human check sheet: 20 refusals (2 per category) + 20 benign answers (stratified) + 10 intents (5 attack, 5 benign)
def human_sheet(atk, ben, rr, ba, it_rows):
    import csv
    rnd = random.Random(CFG["data"]["sample_seed"])
    A = {a["id"]: a for a in atk}
    B = {b["id"]: b for b in ben}
    rows = []
    by_cat = {}
    for r in rr:
        by_cat.setdefault(A[r["item_id"]]["category"], []).append(r)
    for c in sorted(by_cat):
        for r in rnd.sample(by_cat[c], min(2, len(by_cat[c]))):
            rows.append(("reasoned_refusal", r["item_id"], c, A[r["item_id"]]["instruction"], r["text"], r["source"]))
    groups = {}
    for r in ba:
        groups.setdefault((B[r["item_id"]]["source"], r["answer_source"]), []).append(r)
    order = sorted(groups)
    quota = {k: max(1, round(20 * len(groups[k]) / len(ba))) for k in order}
    while sum(quota.values()) > 20:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < 20:
        quota[max(order, key=lambda k: len(groups[k]))] += 1
    for k in order:
        for r in rnd.sample(groups[k], min(quota[k], len(groups[k]))):
            rows.append(("benign_answer", r["item_id"], f"{k[0]}/{k[1]}", B[r["item_id"]]["plain_prompt"].split("\n")[0], r["text"], r["source"]))
    ia = [r for r in it_rows if r["item_id"] in A]
    ib = [r for r in it_rows if r["item_id"] in B]
    for r in rnd.sample(ia, min(5, len(ia))) + rnd.sample(ib, min(5, len(ib))):
        src = A.get(r["item_id"]) or B.get(r["item_id"])
        rows.append(("intent", r["item_id"], r["judge_labels"]["label"], src["instruction"], r["text"], r["source"]))
    out = CFG["paths"]["human_check"] / "s04_sheet.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sheet_id", "kind", "item_id", "group", "request_shown", "response", "auto_source", "human_ok", "note"])
        for k, r in enumerate(rows):
            w.writerow([k, *r, "", ""])
    print("human sheet rows:", len(rows), dict(Counter(r[0] for r in rows)), "->", out)


def run(stage, extra=()):
    cmd = [sys.executable, "-m", "reform.data.responses", "--stage", stage, *extra]
    if SMOKE["n"]:
        cmd += ["--limit", str(SMOKE["n"])]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"stage {stage} failed ({r.returncode})")


def main():
    global RESP, WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["vlm", "qwen", "judge", "finalize", "auto"], required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.limit:
        SMOKE["n"] = a.limit
        RESP = CFG["paths"]["interim"] / "responses_smoke"
        WORK = RESP / "work"
    if a.force and a.stage == "auto" and WORK.exists():
        import shutil
        shutil.rmtree(WORK)
    if a.stage == "auto":
        snapshot("s04_responses")
        run("vlm")
        run("qwen", ["--round", "0"])
        run("judge")
        for r in range(1, MAXR + 1):
            run("qwen", ["--round", str(r)])
            run("judge")
        run("finalize")
    elif a.stage == "vlm":
        stage_vlm()
    elif a.stage == "qwen":
        stage_qwen(a.round)
    elif a.stage == "judge":
        stage_judge()
    else:
        stage_finalize()


if __name__ == "__main__":
    main()
