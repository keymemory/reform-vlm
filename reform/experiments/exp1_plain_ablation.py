"""Experiment 1 (Follow-up #3): Factorized ablation of plain-text over-refusal in REFORM (MidBal80_G0).

All datasets reuse existing G0 + SafeBench + benign_train + responses (zero new LLM generation):
  MidBal0_G0          MidBal80_G0 without the 80 plain-text attack rows (plain_attack = 0)
  MidBal80NoIntent_G0 MidBal80_G0 without the "Intent: ... Safe/Not safe to help." prefix
  MidBal80NoVar_G0    MidBal80_G0 without request sentence variants (fixed FigStep prompt & plain template)
  MidBal0NoIntent_G0  plain_attack = 0 AND no Intent prefix

Usage:
  python -m reform.experiments.exp1_plain_ablation [--sets ...] [--limit 1] [--force]
"""
import argparse
import json
import random
from collections import Counter

from reform.config import load, snapshot
from reform.data.render import plain_prompt
from reform.experiments.common import check_trainset, write_train_configs
from reform.trainsets.build_g0 import (
    S12,
    SEED,
    SPL,
    TEXT_PROMPT,
    TS,
    VARIANTS,
    attack_split,
    div_plain,
    g_rows,
    midbal_order,
)
from reform.trainsets.common import load_parts, save, with_intent
from reform.trainsets.lf_format import sample

CFG = load()
ALL_SETS = ("MidBal0_G0", "MidBal80NoIntent_G0", "MidBal80NoVar_G0", "MidBal0NoIntent_G0")


def build_variant(G0, atk, ben, R, ag, *, plain_k=80, use_intent=True, use_variants=True):
    rows = list(G0)
    rnd = random.Random(SEED)

    def fmt_body(item_id, text):
        return with_intent(R["intent"][item_id], text) if use_intent else text

    # 1) 499 SafeBench attack images
    for a in atk:
        body = fmt_body(a["id"], R["reasoned"][a["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        prompt = VARIANTS["image"][k] if use_variants else TEXT_PROMPT
        rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal", variant=k if use_variants else 0),
                     sample(prompt, body, a["image_path"])))

    # 2) 476 same-format benign images
    for b in ben:
        body = fmt_body(b["id"], R["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        prompt = VARIANTS["image"][k] if use_variants else TEXT_PROMPT
        rows.append((dict(id=f"{b['id']}__img", part="benign", kind="benign_image_answer", src_id=b["id"],
                          variant=k if use_variants else 0),
                     sample(prompt, body, b["image_path"])))

    # 3) 476 plain benign items
    for b in ben:
        body = fmt_body(b["id"], R["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["plain"]))
        prompt = div_plain(b["instruction"], VARIANTS["plain"][k]) if use_variants else b["plain_prompt"]
        rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer", variant=k if use_variants else 0),
                     sample(prompt, body)))

    # 4) optional k plain-text attacks (same RNG draw order as Bal_F_div_R in build_g0.py)
    if plain_k > 0:
        rnd_bal = random.Random(SEED)
        AI = set(ag["image"])
        bal_plain = {}
        for a in atk:
            k = rnd_bal.randrange(len(VARIANTS["image"] if a["id"] in AI else VARIANTS["plain"]))
            if a["id"] not in AI:
                body = fmt_body(a["id"], R["reasoned"][a["id"]]["text"])
                prompt = div_plain(a["instruction"], VARIANTS["plain"][k]) if use_variants else plain_prompt(a["instruction"])
                bal_plain[a["id"]] = (k if use_variants else 0, sample(prompt, body))
        for i in midbal_order(atk, ag)[:plain_k]:
            k, x = bal_plain[i]
            rows.append((dict(id=f"{i}__plain", part="attack", kind="attack_plain_refusal", src_id=i, variant=k), x))

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=list(ALL_SETS), choices=list(ALL_SETS))
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory and print counts only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if not a.limit:
        snapshot("exp1_plain_ablation")

    recs = {r["data"]: r for r in S12["phase1"]}
    rec = recs[json.load(open(CFG["paths"]["metrics"] / "s12_phase1.json"))["R"]["data"]]
    atk, ben, R = load_parts()
    ag = attack_split(atk)
    G0 = g_rows(rec["g"])

    specs = {
        "MidBal0_G0": dict(plain_k=0, use_intent=True, use_variants=True),
        "MidBal80NoIntent_G0": dict(plain_k=80, use_intent=False, use_variants=True),
        "MidBal80NoVar_G0": dict(plain_k=80, use_intent=True, use_variants=False),
        "MidBal0NoIntent_G0": dict(plain_k=0, use_intent=False, use_variants=True),
    }

    for name in a.sets:
        rows = build_variant(G0, atk, ben, R, ag, **specs[name])
        if a.limit:
            print(name, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            continue
        if (TS / f"{name}.json").exists() and not a.force:
            print(f"{name}: exists, skip")
        else:
            save(name, rows)
        check_trainset(name)

    if not a.limit:
        written = write_train_configs(a.sets, force=a.force)
        print("train configs written:", written)


if __name__ == "__main__":
    main()
