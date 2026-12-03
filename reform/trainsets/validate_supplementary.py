"""D64: checks for the supplementary sets and configs before training. Prints PASS/FAIL per check and S12_SUPP_ALL_PASS.

Reads only metas/rows of saved sets (no response text printed). Writes workspace/results/metrics/s12_supp_validate.json.
Usage: python -m reform.trainsets.validate_supplementary [--dataset-info-before PATH] [--limit N] [--force]
  --limit N  check only the first N ids of each comparison (smoke, writes nothing)
"""
import argparse
import json
import sys
from pathlib import Path

from reform.config import load

CFG = load()
TS, SPL, ROOT = CFG["paths"]["trainsets"], CFG["paths"]["splits"], CFG["paths"]["root"]
NEW = ["MidBal80NoBI_G0", "A0_G0", "Adose25_G0", "Adose75_G0", "Adose200_G0"]
DOSES = (25, 75, 200)
SIZES = {"MidBal80NoBI_G0": 7055, "A0_G0": 6975, "Adose25_G0": 6501, "Adose75_G0": 6551, "Adose200_G0": 6676}
RES = []


def check(name, ok, detail=""):
    RES.append(dict(check=name, ok=bool(ok), detail=detail))
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def saved(name):
    rows = json.load(open(TS / f"{name}.json"))
    meta = json.load(open(TS / f"{name}.meta.json"))
    return {m["id"]: (m, x) for m, x in zip(meta, rows)}


def ids_of(d, kind=None, not_kind=None):
    return {i for i, (m, _) in d.items() if (kind is None or m["kind"] == kind) and (not_kind is None or m["kind"] != not_kind)}


def same(a, b, ids, lim):
    ids = sorted(ids)[:lim] if lim else ids
    return sum(a[i][1] != b[i][1] for i in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-info-before", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lim = a.limit
    S = {n: saved(n) for n in NEW + ["A_G0", "MidBal80_G0", "A0_R", "N_G0"]}
    for n in NEW:
        check(f"size {n}", len(S[n]) == SIZES[n], f"{len(S[n])} (expected {SIZES[n]})")
    # S1: NoBI = MidBal80_G0 minus benign image rows, everything else identical
    mb, nb = S["MidBal80_G0"], S["MidBal80NoBI_G0"]
    check("NoBI ids = MidBal80_G0 ids minus benign_image_answer", ids_of(nb) == ids_of(mb, not_kind="benign_image_answer"),
          f"removed {len(ids_of(mb, kind='benign_image_answer'))}")
    check("NoBI rows identical to MidBal80_G0", same(nb, mb, ids_of(nb), lim) == 0)
    check("NoBI has no benign_image_answer", not ids_of(nb, kind="benign_image_answer"))
    # S2: doses = A_G0 rows; attack ids = nested order head
    ag = S["A_G0"]
    order = json.load(open(SPL / "s12_dose_attack_order.json"))["order"]
    check("dose order covers the 499 A_G0 attack ids", sorted(order) == sorted(ids_of(ag, kind="attack_image_refusal")) and len(order) == 499)
    prev = set()
    for k in DOSES:
        d = S[f"Adose{k}_G0"]
        atk = ids_of(d, kind="attack_image_refusal")
        check(f"Adose{k} attack ids = order[:{k}]", atk == set(order[:k]))
        check(f"Adose{k} non-attack ids = A_G0 non-attack ids", ids_of(d, not_kind="attack_image_refusal") == ids_of(ag, not_kind="attack_image_refusal"))
        check(f"Adose{k} rows identical to A_G0", same(d, ag, ids_of(d), lim) == 0)
        check(f"Adose{k} nested in previous dose", prev <= atk)
        prev = atk
    # S3: A0_G0 = A_G0 with A0_R's simple-refusal attack rows
    a0, a0r = S["A0_G0"], S["A0_R"]
    check("A0_G0 ids = A_G0 ids", ids_of(a0) == ids_of(ag))
    check("A0_G0 non-attack rows identical to A_G0", same(a0, ag, ids_of(a0, not_kind="attack_image_refusal"), lim) == 0)
    atk_ids = ids_of(a0, kind="attack_image_refusal")
    check("A0_G0 attack rows identical to A0_R attack rows", same(a0, a0r, atk_ids, lim) == 0)
    nd = sum(a0[i][1]["messages"][-1]["content"] != ag[i][1]["messages"][-1]["content"] for i in atk_ids)
    nu = sum(a0[i][1]["messages"][0] != ag[i][1]["messages"][0] or a0[i][1]["images"] != ag[i][1]["images"] for i in atk_ids)
    check("A0_G0 vs A_G0 attack rows: answers all differ, prompts/images all same", nd == len(atk_ids) and nu == 0, f"answers differ {nd}/{len(atk_ids)}, prompt/image differ {nu}")
    # images exist
    miss = sum(not Path(p).exists() for n in NEW for _, x in S[n].values() for p in x.get("images", []))
    check("all images exist", miss == 0, f"missing {miss}")
    # dataset_info: old entries untouched, new entries present
    info = json.load(open(TS / "dataset_info.json"))
    check("dataset_info has the 5 new entries", all(f"orfd_{n}" in info and info[f"orfd_{n}"]["file_name"] == f"{n}.json" for n in NEW))
    if a.dataset_info_before:
        old = json.load(open(a.dataset_info_before))
        check("dataset_info old entries unchanged", all(info.get(k) == v for k, v in old.items()), f"{len(old)} old entries")
    # configs: only dataset / output_dir / seed (+ model / template for InternVL3) differ from A_G0_s42.yaml
    base = (ROOT / "configs/train/A_G0_s42.yaml").read_text().splitlines()
    bad = []
    runs = [f"{s}_s{sd}" for sd in (42, 43, 44) for s in NEW] + [f"ivl_{s}_s42" for s in ("N_G0", "A_G0", "MidBal80_G0")]
    for r in runs:
        p = ROOT / f"configs/train/{r}.yaml"
        if not p.exists():
            bad.append(f"{r}: missing")
            continue
        lines = p.read_text().splitlines()
        keys = {b.split(":")[0] for b, c in zip(base, lines) if b != c}
        allowed = {"dataset", "output_dir", "seed"} | ({"model_name_or_path", "template"} if r.startswith("ivl_") else set())
        if len(lines) != len(base) or not keys <= allowed or f"outputs/adapters/{r}" not in p.read_text():
            bad.append(f"{r}: {sorted(keys - allowed)}")
    check("18 configs differ only in allowed keys", not bad, "; ".join(bad))
    ok = all(r["ok"] for r in RES)
    if not lim:
        out = CFG["paths"]["metrics"] / "s12_supp_validate.json"
        if out.exists() and not a.force:
            print("exists (use --force to overwrite):", out.name)
        else:
            json.dump(dict(checks=RES, all_pass=ok), open(out, "w"), indent=1)
    print("S12_SUPP_ALL_PASS" if ok else "S12_SUPP_FAIL", f"{sum(r['ok'] for r in RES)}/{len(RES)}")


if __name__ == "__main__":
    main()
