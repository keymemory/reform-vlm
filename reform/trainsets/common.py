"""Library: training-set helpers (load_parts, with_intent, save), imported by build_g0, build_coverage, build_supplementary.

Only the functions those scripts use are kept here. The original full script, written for earlier experiments
that this repository does not reproduce, is kept unchanged in _unused/scripts/trainsets/s05_build.py.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

from reform.data import sources
from reform.config import load
from reform.trainsets.lf_format import dataset_info_entry

CFG = load()
TS = CFG["paths"]["trainsets"]
RESP = CFG["paths"]["interim"] / "responses"


def jl(name):
    return {r["item_id"]: r for r in (json.loads(l) for l in open(RESP / f"{name}.jsonl"))}


def load_parts():
    atk_ids = sources.load_split("train_attack")
    sb = {s["id"]: s for s in sources.safebench()}
    atk = [sb[i] for i in atk_ids]
    ben_all = [json.loads(l) for l in open(CFG["paths"]["processed"] / "benign_train.jsonl")]
    ans = jl("benign_answer")
    ben = [b for b in ben_all if b["id"] in ans]  # items without a validated answer are dropped (same for every set)
    return atk, ben, dict(simple=jl("simple_refusal"), reasoned=jl("reasoned_refusal"), answer=ans, intent=jl("intent"))


def with_intent(intent_row, body):
    return intent_row["text"].strip() + "\n\n" + body


def save(name, rows):
    rnd = random.Random(CFG["data"]["sample_seed"])
    rows = rows[:]
    rnd.shuffle(rows)
    TS.mkdir(parents=True, exist_ok=True)
    json.dump([s for _, s in rows], open(TS / f"{name}.json", "w"), ensure_ascii=False)
    json.dump([m for m, _ in rows], open(TS / f"{name}.meta.json", "w"), ensure_ascii=False)
    info_p = TS / "dataset_info.json"
    info = json.load(open(info_p)) if info_p.exists() else {}
    info[f"orfd_{name}"] = dataset_info_entry(f"{name}.json")
    json.dump(info, open(info_p, "w"), indent=1)
    c = Counter((m["part"], m["kind"]) for m, _ in rows)
    print(f"{name}: {len(rows)} samples", dict(sorted(c.items())))
