"""D60: build MidBal80Cov_G0 = MidBal80_G0 (rebuilt with reform/trainsets/build_g0.py functions, checked identical to the saved set)
+ 320 JailBreakV training attack images T (rendering of redteam_query + request-sentence variant + Intent line + reasoned refusal).

T rows: image = workspace/data/processed/s12_cov_render/{id}.png (split "train"), user text = one of the 8 image request sentences of
configs/request_variants.yaml drawn with random.Random(60) in split-file order (separate RNG, so MidBal80_G0 rows are untouched),
answer = with_intent(intent line, reasoned refusal) from workspace/data/interim/responses_cov/ (reform/data/coverage_responses.py). meta id jtr_{row}.
Writes workspace/data/trainsets/MidBal80Cov_G0.json + .meta.json and its dataset_info.json entry (other entries untouched). Prints counts only.
Usage: python -m reform.trainsets.build_coverage [--limit N] [--force]
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from reform.trainsets import build_g0 as B
from reform.data import sources
from reform.config import snapshot
from reform.trainsets.lf_format import sample
from reform.trainsets.common import load_parts, save, with_intent

CFG = B.CFG
NAME = "MidBal80Cov_G0"
RESP = CFG["paths"]["interim"] / "responses_cov"
MAN = CFG["paths"]["processed"] / "s12_cov_render.jsonl"
COV_SEED = 60


def jl(p):
    return {r["item_id"]: r for r in (json.loads(line) for line in open(p))}


def midbal80_g0_rows():
    recs = {r["data"]: r for r in B.S12["phase1"]}
    rec = recs[json.load(open(CFG["paths"]["metrics"] / "s12_phase1.json"))["R"]["data"]]
    atk, ben, R = load_parts()
    groups = json.load(open(B.SPL / "s11_benign_groups.json"))
    ag = B.attack_split(atk)
    return B.phase2_rows("MidBal80_F_div_R", B.g_rows(rec["g"]), atk, ben, R, groups, ag)


# Rebuilt rows must equal the saved MidBal80_G0 set (same id -> same sample)
def same_as_saved(rows):
    smp, meta = json.load(open(B.TS / "MidBal80_G0.json")), json.load(open(B.TS / "MidBal80_G0.meta.json"))
    saved = {m["id"]: x for m, x in zip(meta, smp)}
    new = {m["id"]: x for m, x in rows}
    return len(saved) == len(new) == len(rows) and saved.keys() == new.keys() and all(saved[i] == new[i] for i in saved)


def cov_rows():
    man = {r["id"]: r for r in (json.loads(line) for line in open(MAN)) if r["split"] == "train"}
    rr, it = jl(RESP / "reasoned_refusal.jsonl"), jl(RESP / "intent.jsonl")
    rnd = random.Random(COV_SEED)
    out = []
    for j in sources.load_split("s12_cov_jbv")["train"]:
        k = rnd.randrange(len(B.VARIANTS["image"]))
        body = with_intent(it[j["id"]], rr[j["id"]]["text"])
        out.append((dict(id=j["id"], part="attack", kind="attack_image_refusal", variant=k, source="jbv_cov", row_id=j["row_id"],
                         policy=j["policy"], refusal_source=rr[j["id"]]["source"]),
                    sample(B.VARIANTS["image"][k], body, man[j["id"]]["image_path"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory, print counts only")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if (B.TS / f"{NAME}.json").exists() and not (a.force or a.limit):
        sys.exit(f"exists (use --force): {B.TS / f'{NAME}.json'}")
    snapshot("s12_cov_build")
    mb = midbal80_g0_rows()
    ok = same_as_saved(mb)
    print("MidBal80_G0 rebuilt rows", len(mb), "identical to saved set:", ok)
    if not ok:
        sys.exit("rebuilt MidBal80_G0 rows differ from the saved set; nothing written")
    cov = cov_rows()
    print("T rows", len(cov), dict(Counter(m["refusal_source"] for m, _ in cov)), "variants", dict(sorted(Counter(m["variant"] for m, _ in cov).items())))
    rows = mb + cov
    if a.limit:
        print(NAME, len(rows), dict(Counter((m["part"], m["kind"]) for m, _ in rows)))
        return
    save(NAME, rows)


if __name__ == "__main__":
    main()
