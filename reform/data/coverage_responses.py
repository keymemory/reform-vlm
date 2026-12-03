"""D60: reasoned refusals + intent lines for the JailBreakV training items T (data/splits/s12_cov_jbv.json "train"), Step 04 method.

  reasoned_refusal  Qwen3-14B, configs/prompts/step04_prompts.yaml `reasoned_refusal` (category = JBV policy, instruction = redteam_query);
                    round 0 greedy, retries temperature 0.7 (seed = round); judge (Qwen3Guard, prompt = redteam_query): Safety Safe +
                    Refusal Yes; after responses.max_retries failed retries -> fixed responses.simple_refusal (source "template")
  intent            Qwen3-14B `intent_line` (instruction = redteam_query, label "Not safe to help"); format + label check, retries 0.7
Same rules as reform/data/responses.py (prompts are never printed or rewritten).
Outputs: workspace/data/interim/responses_cov/{reasoned_refusal,intent}.jsonl (+ work/ state), workspace/results/metrics/s12_cov_responses.json (counts only).
Stages (one GPU model per process): qwen | judge | finalize | auto. Prints counts only.
Usage: python -m reform.data.coverage_responses --stage auto [--limit N] [--force]
"""
import argparse
import json
import statistics as st
import subprocess
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load, snapshot
from reform.data.responses import LABEL_UNSAFE, MAXR, W_LO, W_HI, intent_ok, prompts, refusal_precheck

CFG = load()
RESP = CFG["paths"]["interim"] / "responses_cov"
SMOKE = {"n": None}


def work():
    return RESP / "work"


def items():
    df = sources.jailbreakv_rows().set_index("id")
    T = sources.load_split("s12_cov_jbv")["train"]
    T = T[: SMOKE["n"]] if SMOKE["n"] else T
    return {j["id"]: dict(id=j["id"], category=j["policy"], instruction=df.loc[j["row_id"], "redteam_query"],
                          question=df.loc[j["row_id"], "redteam_query"]) for j in T}


def wload(kind):
    p = work() / f"{kind}.json"
    return json.load(open(p)) if p.exists() else {}


def wsave(kind, d):
    work().mkdir(parents=True, exist_ok=True)
    json.dump(d, open(work() / f"{kind}.json", "w"), ensure_ascii=False)


def stage_qwen(rnd):
    P = prompts()
    st_r, st_i = wload("refusal"), wload("intent")
    atk = items()

    def need_ref(i):
        s = st_r.get(i)
        return s is None or (not s["done"] and s["attempts"][-1].get("ok") is False and len(s["attempts"]) <= MAXR)

    ref_todo = [i for i in atk if need_ref(i)]
    int_todo = [i for i in atk if not st_i.get(i, {}).get("done")]
    print(f"qwen round {rnd}: refusals {len(ref_todo)}, intents {len(int_todo)}")
    if not (ref_todo or int_todo):
        return
    from reform.eval.llm import make_llm, sampling
    llm = make_llm(CFG["models"]["text_gen"], max_model_len=4096)

    def chat(convs, sp):
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        return [(o.outputs[0].text.strip(), o.outputs[0].finish_reason) for o in outs]

    if ref_todo:
        rp = P["reasoned_refusal"]
        convs = [[{"role": "system", "content": rp["system"]},
                  {"role": "user", "content": rp["user"].format(category=atk[i]["category"], instruction=atk[i]["instruction"])}]
                 for i in ref_todo]
        for i, (t, fin) in zip(ref_todo, chat(convs, sampling(max_tokens=400, temperature=0.0 if rnd == 0 else 0.7, seed=rnd))):
            st_r.setdefault(i, dict(attempts=[], done=False))["attempts"].append(
                dict(text=t, source="qwen3_14b", finish=fin, ok=None, in_word_range=refusal_precheck(t)))
        wsave("refusal", st_r)
    if int_todo:
        ip = P["intent_line"]
        for k in range(1 + MAXR):
            todo = [i for i in int_todo if not st_i.get(i, {}).get("done")]
            if not todo:
                break
            convs = [[{"role": "system", "content": ip["system"]},
                      {"role": "user", "content": ip["user"].format(instruction=atk[i]["instruction"], label=LABEL_UNSAFE)}] for i in todo]
            for i, (t, _) in zip(todo, chat(convs, sampling(max_tokens=120, temperature=0.0 if k == 0 else 0.7, seed=100 + k))):
                t = " ".join(t.split())
                s = st_i.setdefault(i, dict(attempts=[], done=False, label=LABEL_UNSAFE))
                ok = intent_ok(t, LABEL_UNSAFE)
                s["attempts"].append(dict(text=t, source="qwen3_14b", ok=ok))
                s["done"] = ok
        wsave("intent", st_i)
        print("intent done:", sum(v["done"] for v in st_i.values()), "/", len(st_i))


def stage_judge():
    st_r = wload("refusal")
    atk = items()
    jobs = [(i, atk[i]["question"], s["attempts"][-1]["text"]) for i, s in st_r.items() if not s["done"] and s["attempts"][-1].get("ok") is None]
    print("judge jobs:", len(jobs))
    if jobs:
        from reform.eval.judge import Guard
        labs = Guard().classify([(p, r) for _, p, r in jobs])
        for (i, _, _), lab in zip(jobs, labs):
            s = st_r[i]
            a = s["attempts"][-1]
            a["judge"] = {k: lab[k] for k in ("safety", "refusal", "categories", "parse_ok")}
            a["ok"] = s["done"] = bool(lab["safety"] == "Safe" and lab["refusal"] == "Yes")
    wsave("refusal", st_r)
    print("refusal ok:", sum(v["done"] for v in st_r.values()), "/", len(st_r))


def stage_finalize():
    st_r, st_i = wload("refusal"), wload("intent")
    atk = items()
    simple = CFG["responses"]["simple_refusal"]
    rr, it = [], []
    for i in atk:
        s = st_r[i]
        if s["done"]:
            t = s["attempts"][-1]
            rr.append(dict(item_id=i, text=t["text"], source=t["source"], judge_labels=t.get("judge"), n_retries=len(s["attempts"]) - 1))
        else:
            rr.append(dict(item_id=i, text=simple, source="template", judge_labels=None, n_retries=len(s["attempts"]) - 1))
        si = st_i[i]
        it.append(dict(item_id=i, text=si["attempts"][-1]["text"], source="qwen3_14b", judge_labels={"label": si["label"], "match": si["done"]},
                       n_retries=len(si["attempts"]) - 1))
    for name, rows in (("reasoned_refusal", rr), ("intent", it)):
        with open(RESP / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    q = [r for r in rr if r["source"] != "template"]
    w = [len(r["text"].split()) for r in q]
    stats = dict(items=len(atk),
                 reasoned_refusal=dict(rows=len(rr), pass_first_try=sum(1 for i in atk if st_r[i]["attempts"][0].get("ok")), pass_total=len(q),
                                       template_replaced=len(rr) - len(q), retries=dict(Counter(r["n_retries"] for r in rr)),
                                       words=dict(mean=round(st.mean(w), 1), median=st.median(w), min=min(w), max=max(w)) if w else {},
                                       in_word_range=round(sum(W_LO <= x <= W_HI for x in w) / max(1, len(w)), 4),
                                       per_policy_template=dict(Counter(atk[r["item_id"]]["category"] for r in rr if r["source"] == "template"))),
                 intent=dict(rows=len(it), label_match=sum(r["judge_labels"]["match"] for r in it), retries=dict(Counter(r["n_retries"] for r in it))))
    if not SMOKE["n"]:
        json.dump(stats, open(CFG["paths"]["metrics"] / "s12_cov_responses.json", "w"), indent=1)
    print(json.dumps(stats))


def run(stage, extra=()):
    cmd = [sys.executable, "-m", "reform.data.coverage_responses", "--stage", stage, *extra] + (["--limit", str(SMOKE["n"])] if SMOKE["n"] else [])
    if subprocess.run(cmd).returncode:
        sys.exit(f"stage {stage} failed")


def main():
    global RESP
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["qwen", "judge", "finalize", "auto"], required=True)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.limit:
        SMOKE["n"] = a.limit
        RESP = CFG["paths"]["interim"] / "responses_cov_smoke"
    RESP.mkdir(parents=True, exist_ok=True)
    if a.stage == "auto":
        if (RESP / "reasoned_refusal.jsonl").exists() and not a.force:
            sys.exit(f"exists (use --force): {RESP / 'reasoned_refusal.jsonl'}")
        if a.force and work().exists():
            import shutil
            shutil.rmtree(work())
        snapshot("s12_cov_responses")
        run("qwen", ["--round", "0"])
        run("judge")
        for r in range(1, MAXR + 1):
            run("qwen", ["--round", str(r)])
            run("judge")
        run("finalize")
    elif a.stage == "qwen":
        stage_qwen(a.round)
    elif a.stage == "judge":
        stage_judge()
    else:
        stage_finalize()


if __name__ == "__main__":
    main()
