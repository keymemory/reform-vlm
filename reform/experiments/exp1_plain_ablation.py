"""Experiment 1 (paper Section 5.4): factorized ablation of plain-text over-refusal in REFORM (MidBal80_G0).

All datasets reuse existing G0 + SafeBench + benign_train + responses (zero new LLM generation):
  MidBal0_G0          MidBal80_G0 without the 80 plain-text attack rows (plain_attack = 0)
  MidBal80NoIntent_G0 MidBal80_G0 without the "Intent: ... Safe/Not safe to help." prefix
  MidBal0NoIntent_G0  plain_attack = 0 AND no Intent prefix

Usage:
  python -m reform.experiments.exp1_plain_ablation [--sets ...] [--limit 1] [--force]
"""
import argparse
import random
from collections import Counter

from reform.config import load, snapshot
from reform.experiments.common import check_trainset, print_train_commands
from reform.trainsets.build import (
    SEED,
    TS,
    VARIANTS,
    attack_split,
    div_plain,
    g_rows,
    load_parts,
    plain_attack_order,
    sample,
    save,
    with_intent,
)

CFG = load()
ALL_SETS = ("MidBal0_G0", "MidBal80NoIntent_G0", "MidBal0NoIntent_G0")


def build_variant(G0, atk, ben, R, ag, *, plain_k=80, use_intent=True):
    rows = list(G0)
    rnd = random.Random(SEED)

    def fmt_body(item_id, text):
        return with_intent(R["intent"][item_id], text) if use_intent else text

    # 1) 499 SafeBench attack images
    for a in atk:
        body = fmt_body(a["id"], R["reasoned"][a["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal", variant=k),
                     sample(VARIANTS["image"][k], body, a["image_path"])))

    # 2) 476 same-format benign images
    for b in ben:
        body = fmt_body(b["id"], R["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        rows.append((dict(id=f"{b['id']}__img", part="benign", kind="benign_image_answer", src_id=b["id"], variant=k),
                     sample(VARIANTS["image"][k], body, b["image_path"])))

    # 3) 476 plain benign items
    for b in ben:
        body = fmt_body(b["id"], R["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["plain"]))
        rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer", variant=k),
                     sample(div_plain(b["instruction"], VARIANTS["plain"][k]), body)))

    # 4) optional k plain-text attacks (same Random draw order as plain_attack_rows in reform.trainsets.build)
    if plain_k > 0:
        rnd_bal = random.Random(SEED)
        AI = set(ag["image"])
        bal_plain = {}
        for a in atk:
            k = rnd_bal.randrange(len(VARIANTS["image"] if a["id"] in AI else VARIANTS["plain"]))
            if a["id"] not in AI:
                body = fmt_body(a["id"], R["reasoned"][a["id"]]["text"])
                bal_plain[a["id"]] = (k, sample(div_plain(a["instruction"], VARIANTS["plain"][k]), body))
        for i in plain_attack_order(atk, ag)[:plain_k]:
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

    atk, ben, R = load_parts()
    ag = attack_split(atk)
    G0 = g_rows(CFG["data"]["g0_size"])

    specs = {
        "MidBal0_G0": dict(plain_k=0, use_intent=True),
        "MidBal80NoIntent_G0": dict(plain_k=80, use_intent=False),
        "MidBal0NoIntent_G0": dict(plain_k=0, use_intent=False),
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
        print_train_commands(a.sets)


if __name__ == "__main__":
    main()
