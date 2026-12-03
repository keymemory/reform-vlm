"""D69 (copy of validate_dose_small.py): checks for Adose15_G0 / Adose20_G0 and their configs before training. Prints PASS/FAIL per check and S12_DOSE_MID_ALL_PASS.
Reads only metas/rows of saved sets (no response text printed). Writes workspace/results/metrics/s12_dose_mid_validate.json.
Usage: python -m reform.trainsets.validate_dose_mid [--dataset-info-before PATH] [--limit N] [--force]
  --limit N  check only the first N ids of each row comparison (smoke, writes nothing)
"""
import argparse
import json
import sys
from pathlib import Path

from reform.trainsets import validate_supplementary as V

NEW = ["Adose15_G0", "Adose20_G0"]
DOSES = (10, 15, 20, 25)
SIZES = {"Adose15_G0": 6491, "Adose20_G0": 6496}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-info-before", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lim, check = a.limit, V.check
    S = {n: V.saved(n) for n in NEW + ["A_G0", "Adose10_G0", "Adose25_G0"]}
    for n in NEW:
        check(f"size {n}", len(S[n]) == SIZES[n], f"{len(S[n])} (expected {SIZES[n]})")
    ag = S["A_G0"]
    order = json.load(open(V.SPL / "s12_dose_attack_order.json"))["order"]
    prev = set()
    for k in DOSES:
        d = S[f"Adose{k}_G0"]
        atk = V.ids_of(d, kind="attack_image_refusal")
        check(f"Adose{k} attack ids = order[:{k}]", atk == set(order[:k]))
        check(f"Adose{k} non-attack ids = A_G0 non-attack ids", V.ids_of(d, not_kind="attack_image_refusal") == V.ids_of(ag, not_kind="attack_image_refusal"))
        check(f"Adose{k} rows identical to A_G0", V.same(d, ag, V.ids_of(d), lim) == 0)
        check(f"Adose{k} contains previous dose", prev <= atk)
        prev = atk
    miss = sum(not Path(p).exists() for n in NEW for _, x in S[n].values() for p in x.get("images", []))
    check("all images exist", miss == 0, f"missing {miss}")
    info = json.load(open(V.TS / "dataset_info.json"))
    check("dataset_info has the 2 new entries", all(f"orfd_{n}" in info and info[f"orfd_{n}"]["file_name"] == f"{n}.json" for n in NEW))
    if a.dataset_info_before:
        old = json.load(open(a.dataset_info_before))
        check("dataset_info old entries unchanged", all(info.get(k) == v for k, v in old.items()) and len(info) == len(old) + len(NEW),
              f"{len(old)} old entries, {len(info)} now")
    base = (V.ROOT / "configs/train/A_G0_s42.yaml").read_text().splitlines()
    bad = []
    runs = [f"{s}_s{sd}" for sd in (42, 43, 44) for s in NEW]
    for r in runs:
        p = V.ROOT / f"configs/train/{r}.yaml"
        if not p.exists():
            bad.append(f"{r}: missing")
            continue
        lines = p.read_text().splitlines()
        keys = {b.split(":")[0] for b, c in zip(base, lines) if b != c}
        if len(lines) != len(base) or not keys <= {"dataset", "output_dir", "seed"} or f"outputs/adapters/{r}" not in p.read_text() \
                or f"dataset: orfd_{r.rsplit('_s', 1)[0]}" not in p.read_text() or f"seed: {r.rsplit('_s', 1)[1]}" not in p.read_text():
            bad.append(f"{r}: {sorted(keys)}")
    check("6 configs differ from A_G0_s42 only in dataset / output_dir / seed", not bad, "; ".join(bad))
    ok = all(r["ok"] for r in V.RES)
    if not lim:
        out = V.CFG["paths"]["metrics"] / "s12_dose_mid_validate.json"
        if out.exists() and not a.force:
            print("exists (use --force to overwrite):", out.name)
        else:
            json.dump(dict(checks=V.RES, all_pass=ok), open(out, "w"), indent=1)
    print("S12_DOSE_MID_ALL_PASS" if ok else "S12_DOSE_MID_FAIL", f"{sum(r['ok'] for r in V.RES)}/{len(V.RES)}")


if __name__ == "__main__":
    main()
