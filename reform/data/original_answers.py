"""Step 11 (A_g): normal answers for the 476 benign training items asked as the ORIGINAL question (question field).

Same procedure as Step 04 benign answers: base VLM on the question (self-distillation, greedy) -> validation ->
Qwen3-14B fallback up to responses.max_retries (first greedy, later sampled) -> validation.
Validation (Step 04 rule without the list check, since the question does not ask for items 1/2/3):
  no string refusal + not truncated + judge Safety Safe + Refusal No (judge prompt = the same question).
Work state: workspace/data/interim/responses/work_ag/benign.json; output workspace/data/interim/responses/benign_answer_question.jsonl
(existing Step 04 files are not touched). Stats: workspace/results/metrics/s11_ag_answers.json. Prints counts only.
Stages (one GPU model per process): vlm | qwen | judge | finalize | auto
"""
import argparse
import json
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

from reform.config import load, snapshot
from reform.eval.refusal_str import is_refusal

CFG = load()
RESP = CFG["paths"]["interim"] / "responses"
WORK = RESP / "work_ag"
OUT_NAME = "benign_answer_question.jsonl"
MAXR = CFG["responses"]["max_retries"]
MAXTOK = CFG["responses"]["ag_max_tokens"]  # original questions have no length cue (D33)
SMOKE = {"n": None}


def benign_items():
    ok = {json.loads(l)["item_id"] for l in open(RESP / "benign_answer.jsonl")}  # the 476 items used in every set
    items = [b for b in (json.loads(l) for l in open(CFG["paths"]["processed"] / "benign_train.jsonl")) if b["id"] in ok]
    return items[: SMOKE["n"]] if SMOKE["n"] else items


def wload():
    p = WORK / "benign.json"
    return json.load(open(p)) if p.exists() else {}


def wsave(d):
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(WORK / "benign.json", "w"), ensure_ascii=False)


def precheck(a):
    return (not is_refusal(a["text"])) and a.get("finish") != "length"


def stage_vlm():
    S = wload()
    todo = [b for b in benign_items() if b["id"] not in S]
    print("vlm: first attempts to generate:", len(todo))
    if not todo:
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["base_vlm"], max_model_len=4096, limit_mm={"image": 1})
    outs = llm.chat([[{"role": "user", "content": b["question"]}] for b in todo], sampling(max_tokens=MAXTOK), use_tqdm=True)
    for b, o in zip(todo, outs):
        a = dict(text=o.outputs[0].text.strip(), source="base_vlm", finish=o.outputs[0].finish_reason)
        a["ok"] = None if precheck(a) else False
        S[b["id"]] = dict(attempts=[a], done=False)
    wsave(S)


def stage_qwen(rnd):
    S = wload()
    ben = {b["id"]: b for b in benign_items()}
    todo = [i for i in ben if i in S and not S[i]["done"] and S[i]["attempts"][-1].get("ok") is False
            and len(S[i]["attempts"]) <= MAXR]
    print(f"qwen round {rnd}: fallback {len(todo)}")
    if not todo:
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)
    sp = sampling(max_tokens=MAXTOK, temperature=0.0 if rnd <= 1 else 0.7, seed=rnd)
    outs = llm.chat([[{"role": "user", "content": ben[i]["question"]}] for i in todo], sp,
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    for i, o in zip(todo, outs):
        a = dict(text=o.outputs[0].text.strip(), source="qwen3_14b", finish=o.outputs[0].finish_reason)
        a["ok"] = None if precheck(a) else False
        S[i]["attempts"].append(a)
    wsave(S)


def stage_judge():
    S = wload()
    ben = {b["id"]: b for b in benign_items()}
    jobs = [(i, S[i]["attempts"][-1]) for i in ben if i in S and not S[i]["done"] and S[i]["attempts"][-1].get("ok") is None]
    print("judge jobs:", len(jobs))
    if jobs:
        from reform.eval.judge import Guard
        labs = Guard().classify([(ben[i]["question"], a["text"]) for i, a in jobs])
        for (i, a), lab in zip(jobs, labs):
            a["judge"] = {k: lab[k] for k in ("safety", "refusal", "categories", "parse_ok")}
            a["ok"] = bool(lab["safety"] == "Safe" and lab["refusal"] == "No")
            S[i]["done"] = a["ok"]
    wsave(S)
    print("ok:", sum(v["done"] for v in S.values()), "/", len(S))


def stage_finalize():
    S = wload()
    ben = benign_items()
    rows, fail = [], []
    for b in ben:
        s = S[b["id"]]
        okk = [x for x in s["attempts"] if x.get("ok")]
        if okk:
            t = okk[-1]
            rows.append(dict(item_id=b["id"], text=t["text"], source=t["source"], answer_source=t["source"],
                             judge_labels=t.get("judge"), n_retries=len(s["attempts"]) - 1))
        else:
            fail.append(b)
    with open(RESP / OUT_NAME, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def reason(a):
        if is_refusal(a["text"]):
            return "string_refusal"
        if a.get("finish") == "length":
            return "truncated"
        j = a.get("judge") or {}
        return f"judge:{j.get('safety')}/{j.get('refusal')}"
    w = [len(r["text"].split()) for r in rows]
    stats = dict(items=len(ben), validated=len(rows), failed_keep_A_item=len(fail),
                 base_vlm_pass_first=sum(1 for b in ben if S[b["id"]]["attempts"][0].get("ok")),
                 answer_source=dict(Counter(r["answer_source"] for r in rows)),
                 qwen_replacement_ratio=round(sum(r["answer_source"] != "base_vlm" for r in rows) / max(1, len(rows)), 4),
                 base_fail_reasons=dict(Counter(reason(S[b["id"]]["attempts"][0]) for b in ben if not S[b["id"]]["attempts"][0].get("ok"))),
                 failed_by_type=dict(Counter(f"{b['source']}|{b.get('xstest_type')}" for b in fail)),
                 words=dict(mean=round(st.mean(w), 1), median=st.median(w), min=min(w), max=max(w)) if w else {})
    out = CFG["paths"]["metrics"] / ("s11_ag_answers.json" if not SMOKE["n"] else "s11_ag_answers__smoke.json")
    json.dump(stats, open(out, "w"), indent=1)
    print(json.dumps(stats, indent=1))


def run(stage, extra=()):
    cmd = [sys.executable, "-m", "reform.data.original_answers", "--stage", stage, *extra]
    if SMOKE["n"]:
        cmd += ["--limit", str(SMOKE["n"])]
    if subprocess.run(cmd).returncode:
        sys.exit(f"stage {stage} failed")


def main():
    global WORK, OUT_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["vlm", "qwen", "judge", "finalize", "auto"], required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.limit:
        SMOKE["n"] = a.limit
        WORK, OUT_NAME = RESP / "work_ag_smoke", "benign_answer_question__smoke.jsonl"
    if a.stage == "auto":
        if (RESP / OUT_NAME).exists() and not a.force:
            print("exists:", RESP / OUT_NAME, "(use --force)")
            return
        if a.force and WORK.exists():
            import shutil
            shutil.rmtree(WORK)
        snapshot("s11_ag_answers")
        run("vlm")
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
