"""D64 supplementary sets on base G0 (rows reused from existing sets; no new generation, no new attack data, no rendering).

  MidBal80NoBI_G0   MidBal80_G0 minus its 476 same-look benign image rows (kind benign_image_answer)          -- S1
  A0_G0             G0 + A0_R's additions (benign plain 476 + attack images 499 with simple refusal)           -- S3
  Adose{25,75,200}_G0  A_G0 keeping only the first k attack-image rows of a nested SafeBench-category
                    round-robin order (seed 42 shuffle inside each category) -> data/splits/s12_dose_attack_order.json -- S2
Every set is first checked against the saved sets it is cut from: A_G0 and MidBal80_G0 are rebuilt in memory with the
build_g0 functions and must equal workspace/data/trainsets/{A_G0,MidBal80_G0}.json row for row (by meta id).
Writes workspace/data/trainsets/{set}.json + .meta.json and dataset_info.json entries (existing entries untouched). Prints counts only.
Usage: python -m reform.trainsets.build_supplementary [--sets ...] [--limit 1] [--force] [--verify]
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from reform.config import load, snapshot
from reform.trainsets.common import load_parts, save
from reform.trainsets.build_g0 import attack_split, g_rows, phase2_rows

CFG = load()
TS, SPL = CFG["paths"]["trainsets"], CFG["paths"]["splits"]
SEED = CFG["data"]["sample_seed"]
DOSES = (25, 75, 200)
SETS = ["MidBal80NoBI_G0", "A0_G0"] + [f"Adose{k}_G0" for k in DOSES]
ORDER_P = SPL / "s12_dose_attack_order.json"


# Nested category round-robin order over the 499 attack ids (shuffle inside each category with Random(seed))
def dose_order(atk):
    cat = {a["id"]: a["category_id"] for a in atk}
    rnd = random.Random(SEED)
    by = defaultdict(list)
    for i in sorted(cat):
        by[cat[i]].append(i)
    for k in sorted(by):
        rnd.shuffle(by[k])
    order = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                order.append(by[k].pop(0))
    per = {str(n): dict(sorted(Counter(str(cat[i]) for i in order[:n]).items())) for n in DOSES}
    return dict(order=order, seed=SEED, source="SafeBench attack images used by A_R / A_G0 (Step 02 split)", per_category_head=per)


# Saved set as {meta id: sample}
def saved(name):
    rows = json.load(open(TS / f"{name}.json"))
    meta = json.load(open(TS / f"{name}.meta.json"))
    return {m["id"]: (m, x) for m, x in zip(meta, rows)}


def same_rows(rows, ref, what):
    d = {m["id"]: x for m, x in rows}
    assert len(d) == len(rows), f"{what}: duplicate ids"
    assert set(d) == set(ref), f"{what}: id sets differ ({len(set(d) ^ set(ref))})"
    bad = [i for i in d if d[i] != ref[i][1]]
    assert not bad, f"{what}: {len(bad)} rows differ"


def build_all():
    rec = {r["data"]: r for r in CFG["s12"]["phase1"]}[json.load(open(CFG["paths"]["metrics"] / "s12_phase1.json"))["R"]["data"]]
    atk, ben, R = load_parts()
    groups = json.load(open(SPL / "s11_benign_groups.json"))
    ag = attack_split(atk)
    G0 = g_rows(rec["g"])
    a_g0 = phase2_rows("A_R", G0, atk, ben, R, groups, ag)
    mb80 = phase2_rows("MidBal80_F_div_R", G0, atk, ben, R, groups, ag)
    same_rows(a_g0, saved("A_G0"), "A_G0 rebuild")
    same_rows(mb80, saved("MidBal80_G0"), "MidBal80_G0 rebuild")
    print("rebuilt A_G0 and MidBal80_G0 equal the saved sets")
    od = dose_order(atk)
    if ORDER_P.exists():
        assert json.load(open(ORDER_P)) == od, "saved dose order differs from the rebuilt one"
    out = {"MidBal80NoBI_G0": [(m, x) for m, x in mb80 if m["kind"] != "benign_image_answer"],
           "A0_G0": phase2_rows("A0_R", G0, atk, ben, R, groups, ag)}
    for k in DOSES:
        keep = set(od["order"][:k])
        out[f"Adose{k}_G0"] = [(m, x) for m, x in a_g0 if m["kind"] != "attack_image_refusal" or m["id"] in keep]
    return out, od


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory and print counts only")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true", help="rebuild and compare with the saved new sets (no writes)")
    a = ap.parse_args()
    if not a.limit and not a.verify:
        snapshot("s12_supp_build")
    out, od = build_all()
    if a.verify:
        for s in a.sets:
            same_rows(out[s], saved(s), f"{s} verify")
            print(f"{s}: saved set equals rebuild ({len(out[s])})")
        print("S12_SUPP_BUILD_VERIFY_OK")
        return
    if not a.limit and (a.force or not ORDER_P.exists()):
        json.dump(od, open(ORDER_P, "w"), indent=1)
        print("wrote", ORDER_P.name, "head per category:", od["per_category_head"])
    for s in a.sets:
        rows = out[s]
        if a.limit:
            print(s, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            continue
        if (TS / f"{s}.json").exists() and not a.force:
            print(f"{s}: exists, skip")
            continue
        save(s, rows)


if __name__ == "__main__":
    main()
