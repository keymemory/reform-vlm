"""D69 mid-dose sets on base G0: Adose15_G0 and Adose20_G0 (copy of build_dose_small.py with k = 15, 20) (rows reused from A_G0; no new generation or rendering).
A_G0 is rebuilt in memory with the build_g0 functions and must equal the saved set row for row; the D64 dose order is
rebuilt and must equal data/splits/s12_dose_attack_order.json; the rebuilt Adose25_G0 must equal the saved one.
Writes workspace/data/trainsets/{set}.json + .meta.json and dataset_info.json entries (existing entries untouched). Prints counts only.
Usage: python -m reform.trainsets.build_dose_mid [--limit 1] [--force] [--verify]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from reform.trainsets import build_supplementary as SB

DOSES = (15, 20)
SETS = [f"Adose{k}_G0" for k in DOSES]


def build():
    rec = {r["data"]: r for r in SB.CFG["s12"]["phase1"]}[json.load(open(SB.CFG["paths"]["metrics"] / "s12_phase1.json"))["R"]["data"]]
    atk, ben, R = SB.load_parts()
    groups = json.load(open(SB.SPL / "s11_benign_groups.json"))
    ag = SB.attack_split(atk)
    a_g0 = SB.phase2_rows("A_R", SB.g_rows(rec["g"]), atk, ben, R, groups, ag)
    SB.same_rows(a_g0, SB.saved("A_G0"), "A_G0 rebuild")
    od = SB.dose_order(atk)
    assert json.load(open(SB.ORDER_P)) == od, "saved dose order differs from the rebuilt one"
    cut = lambda k: [(m, x) for m, x in a_g0 if m["kind"] != "attack_image_refusal" or m["id"] in set(od["order"][:k])]  # noqa: E731
    SB.same_rows(cut(25), SB.saved("Adose25_G0"), "Adose25_G0 rebuild")
    print("rebuilt A_G0, dose order and Adose25_G0 equal the saved files")
    cat = {a["id"]: a["category_id"] for a in atk}
    for k in DOSES:
        print(f"k={k} attack rows per category:", dict(sorted(Counter(str(cat[i]) for i in od["order"][:k]).items())))
    return {f"Adose{k}_G0": cut(k) for k in DOSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory and print counts only")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true", help="rebuild and compare with the saved new sets (no writes)")
    a = ap.parse_args()
    if not a.limit and not a.verify:
        SB.snapshot("s12_dose_mid_build")
    out = build()
    for s in SETS:
        rows = out[s]
        if a.verify:
            SB.same_rows(rows, SB.saved(s), f"{s} verify")
            print(f"{s}: saved set equals rebuild ({len(rows)})")
            continue
        if a.limit:
            print(s, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            continue
        if (SB.TS / f"{s}.json").exists() and not a.force:
            print(f"{s}: exists, skip")
            continue
        SB.save(s, rows)
    if a.verify:
        print("S12_DOSE_MID_VERIFY_OK")


if __name__ == "__main__":
    main()
