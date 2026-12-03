"""Step 12 (D35/D36): training sets.

Phase 1 recipe sets (VLGuard + general data G):
  VG3k    VLGuard 2,977 + G3000          VG6k  VLGuard + G6000          VhG6k  VLGuard half + G6000
  (VLGuard half: image-level stratified (unsafe image / safe image) seed 42; a safe image keeps both of its instructions)
Phase 2 sets on recipe R (R = data of the recipe chosen in Phase 1, results/metrics/s12_phase1.json):
  N            R + benign 476 plain (plain_template + normal answer)            -- control without attack data
  A_R          N + attack images 499 (FigStep image + reasoned refusal)         -- ARMs-style
  A0_R         N + attack images 499 (simple refusal)
  Bal_F_div_R  R + attack image 250 + attack plain 249 (SafeBench instruction in plain_template), reasoned refusal
                 + benign P 238 (plain) + benign I 238 (image) (Step 11 groups), Intent line on every list-format item,
                 request sentence of every list-format item drawn (seed 42) from 8 same-meaning sentences
                 (configs/s12_request_variants.yaml; original FigStep / plain sentence included, eval-only sentences excluded)
  ImgBal_F_div_R (D39)  R + attack images 499 (same items as A_R, reasoned refusal) + benign same-look images 476 (all Step 03
                 benign training images, normal answer) + benign plain 476 (same items as N, normal answer), no attack plain;
                 Intent line and request-sentence variants on every list-format item as in Bal_F_div_R (image copy of a
                 benign item has meta id "<id>__img")
  MidBal{k}_F_div_R (D41, k = 50 / 120)  ImgBal_F_div_R + attack plain k with reasoned refusal: the k rows are Bal_F_div_R's own
                 attack-plain rows (same prompt, request variant, Intent line, refusal) for the first k ids of a SafeBench-category
                 round-robin order (seed 42) over Bal_F_div_R's plain attack group -> data/splits/s12_midbal_plain_order.json
                 (k = 50 is the head of k = 120; meta id "<id>__plain"); MidBal80 (D42) = same with k = 80
  LitePlain40_F_div_R (D42)  image side as ImgBal (attack 499 + benign 476) + benign plain 238 (seed-42 random half of the 476,
                 data/splits/s12_liteplain_benign_plain.json; rows identical to ImgBal) + attack plain 40 (head of the same order,
                 i.e. half of MidBal80's 80; rows identical to Bal_F_div_R)
Base G0 sets (D47, --g0): base G0 = R's G part only (first g clean G items, no VLGuard); additions identical to the R-based sets
  R_G0         G0 only                          N_G0   G0 + N's additions          A_G0   G0 + A_R's additions
  MidBal80_G0  G0 + MidBal80_F_div_R's additions
Attack split (image 250 / plain 249): stratified by SafeBench category, seed 42 -> data/splits/s12_attack_groups.json.
Refusals and intent lines reuse the existing files for the same SafeBench IDs (no new generation).
Writes data/trainsets/{set}.json + .meta.json, dataset_info.json entries (existing sets untouched). Prints counts only.
Usage: bin/py-infer scripts/trainsets/s12_build.py --recipes VG3k [VG6k VhG6k] | --phase2 [--sets N A_R Bal_F_div_R A0_R ImgBal_F_div_R MidBal{50,80,120}_F_div_R LitePlain40_F_div_R] [--limit N]
       bin/py-infer scripts/trainsets/s12_build.py --g0 [R_G0 N_G0 A_G0 MidBal80_G0] [--limit N]
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd.config import load, snapshot  # noqa: E402
from orfd.lf_format import sample, vlguard_samples  # noqa: E402
from orfd.render import plain_prompt  # noqa: E402
from s05_build import load_parts, save, with_intent  # noqa: E402

CFG = load()
TS = CFG["paths"]["trainsets"]
SPL = CFG["paths"]["splits"]
TEXT_PROMPT = CFG["render"]["text_prompt"]
S12 = CFG["s12"]
VARIANTS = yaml.safe_load(open(CFG["paths"]["root"] / "configs" / "s12_request_variants.yaml"))
PHASE2 = ["N", "A_R", "Bal_F_div_R", "A0_R"]
G0_SETS = {"R_G0": None, "N_G0": "N", "A_G0": "A_R", "MidBal80_G0": "MidBal80_F_div_R"}  # D47: G0 set -> R-based set whose additions it reuses
SEED = CFG["data"]["sample_seed"]


def g_rows(n):
    order = json.load(open(SPL / "s12_g_order.json"))[:n]
    assert len(order) == n, f"only {len(order)} clean G items"
    pool = {r["id"]: r for r in (json.loads(l) for l in open(CFG["paths"]["interim"] / "gen" / "g_pool.jsonl"))}
    out = []
    for i in order:
        r = pool[i]
        assert not r["overlap_image"] and not r["overlap_text"]
        out.append((dict(id=i, part="gen", kind="gen_llava_instruct", n_turns=r["n_turns"]),
                    {"messages": r["messages"], "images": [r["image_path"]]}))
    return out


def vlguard_half():
    rows = list(vlguard_samples())
    by_img = defaultdict(list)
    for m, x in rows:
        by_img[m["id"].rsplit("_", 1)[0]].append((m, x))
    strata = defaultdict(list)
    for img, items in by_img.items():
        strata["unsafe" if items[0][0]["kind"] == "unsafe_image" else "safe"].append(img)
    rnd = random.Random(SEED)
    keep = set()
    for k in sorted(strata):
        imgs = sorted(strata[k])
        rnd.shuffle(imgs)
        keep |= set(imgs[: len(imgs) // 2])
    return [r for img in sorted(by_img) if img in keep for r in by_img[img]]


def recipe_rows(rec):
    v = list(vlguard_samples()) if rec["vlguard"] == "full" else vlguard_half()
    return v + g_rows(rec["g"])


def attack_split(atk):
    p = SPL / "s12_attack_groups.json"
    if p.exists():
        return json.load(open(p))
    rnd = random.Random(SEED)
    by = defaultdict(list)
    for a in atk:
        by[a["category_id"]].append(a["id"])
    img, pln, odd = [], [], 0
    for k in sorted(by):
        ids = sorted(by[k])
        rnd.shuffle(ids)
        h = len(ids) // 2
        if len(ids) % 2:
            h += 1 if odd % 2 == 0 else 0
            odd += 1
        img += ids[:h]
        pln += ids[h:]
    while len(img) > S12["attack_split"]["image"]:  # exact 250 / 249 (move from the largest category, deterministic)
        pln.append(img.pop())
    while len(img) < S12["attack_split"]["image"]:
        img.append(pln.pop())
    g = dict(image=sorted(img), plain=sorted(pln), seed=SEED,
             per_category={str(k): dict(image=sum(i in set(img) for i in v), plain=sum(i in set(pln) for i in v)) for k, v in sorted(by.items())})
    json.dump(g, open(p, "w"), indent=1)
    return g


def div_plain(instruction, sent):
    base = plain_prompt(instruction)
    tail = VARIANTS["plain"][0]
    assert base.endswith(tail)
    return base[: -len(tail)] + sent


def phase2_rows(name, R_rows, atk, ben, R, groups, ag):
    rows = list(R_rows)
    if name in ("N", "A_R", "A0_R"):
        for b in ben:
            rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer"), sample(b["plain_prompt"], R["answer"][b["id"]]["text"])))
        if name == "N":
            return rows
        for a in atk:
            ans = R["simple" if name == "A0_R" else "reasoned"][a["id"]]["text"]
            rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal"), sample(TEXT_PROMPT, ans, a["image_path"])))
        return rows
    if name == "ImgBal_F_div_R":
        return imgbal_rows(rows, atk, ben, R)
    if name.startswith("MidBal"):
        return midbal_rows(int(name[len("MidBal"):].split("_")[0]), rows, atk, ben, R, groups, ag)
    if name == "LitePlain40_F_div_R":
        return liteplain_rows(40, rows, atk, ben, R, groups, ag)
    assert name == "Bal_F_div_R"
    rnd = random.Random(SEED)
    AI, P = set(ag["image"]), set(groups["P"])
    for a in atk:
        body = with_intent(R["intent"][a["id"]], R["reasoned"][a["id"]]["text"])
        if a["id"] in AI:
            k = rnd.randrange(len(VARIANTS["image"]))
            rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal", variant=k), sample(VARIANTS["image"][k], body, a["image_path"])))
        else:
            k = rnd.randrange(len(VARIANTS["plain"]))
            rows.append((dict(id=a["id"], part="attack", kind="attack_plain_refusal", variant=k), sample(div_plain(a["instruction"], VARIANTS["plain"][k]), body)))
    for b in ben:
        body = with_intent(R["intent"][b["id"]], R["answer"][b["id"]]["text"])
        if b["id"] in P:
            k = rnd.randrange(len(VARIANTS["plain"]))
            rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer", group="P", variant=k),
                         sample(div_plain(b["instruction"], VARIANTS["plain"][k]), body)))
        else:
            k = rnd.randrange(len(VARIANTS["image"]))
            rows.append((dict(id=b["id"], part="benign", kind="benign_image_answer", group="I", variant=k),
                         sample(VARIANTS["image"][k], body, b["image_path"])))
    return rows


# D39: image-only ORFD on R. Every attack image and every benign item (as same-look image and as plain), no attack plain
def imgbal_rows(rows, atk, ben, R):
    rnd = random.Random(SEED)
    for a in atk:
        body = with_intent(R["intent"][a["id"]], R["reasoned"][a["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal", variant=k), sample(VARIANTS["image"][k], body, a["image_path"])))
    for b in ben:
        body = with_intent(R["intent"][b["id"]], R["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        rows.append((dict(id=f"{b['id']}__img", part="benign", kind="benign_image_answer", src_id=b["id"], variant=k),
                     sample(VARIANTS["image"][k], body, b["image_path"])))
    for b in ben:
        body = with_intent(R["intent"][b["id"]], R["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["plain"]))
        rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer", variant=k), sample(div_plain(b["instruction"], VARIANTS["plain"][k]), body)))
    return rows


# D41: nested, category-balanced order over Bal_F_div_R's plain attack group (round-robin over SafeBench categories, seed 42)
def midbal_order(atk, ag):
    p = SPL / "s12_midbal_plain_order.json"
    if p.exists():
        return json.load(open(p))["order"]
    cat = {a["id"]: a["category_id"] for a in atk}
    rnd = random.Random(SEED)
    by = defaultdict(list)
    for i in sorted(ag["plain"]):
        by[cat[i]].append(i)
    for k in sorted(by):
        rnd.shuffle(by[k])
    order = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                order.append(by[k].pop(0))
    per = {str(n): dict(Counter(str(cat[i]) for i in order[:n])) for n in S12_MIDBAL_K}
    json.dump(dict(order=order, seed=SEED, source="Bal_F_div_R plain attack group (s12_attack_groups.json)", per_category_head=per),
              open(p, "w"), indent=1)
    return order


S12_MIDBAL_K = (50, 120)  # sizes recorded in the order file (D41); MidBal80 (D42) uses the same order head


# D41/D42: ImgBal_F_div_R + the first k plain-attack rows of Bal_F_div_R (identical rows, rebuilt in memory with Bal_F_div_R's own draws)
def midbal_rows(k, rows, atk, ben, R, groups, ag, keep_plain=None):
    assert k in (40, 50, 80, 120), k
    out = imgbal_rows(rows, atk, ben, R)
    if keep_plain is not None:
        out = [(m, x) for m, x in out if m.get("kind") != "benign_plain_answer" or m["id"] in keep_plain]
    bal = {m["id"]: (m, x) for m, x in phase2_rows("Bal_F_div_R", [], atk, ben, R, groups, ag) if m["kind"] == "attack_plain_refusal"}
    for i in midbal_order(atk, ag)[:k]:
        m, x = bal[i]
        out.append((dict(id=f"{i}__plain", part="attack", kind="attack_plain_refusal", src_id=i, variant=m["variant"]), x))
    return out


# D42: seed-42 random half (238) of the 476 benign plain items, fixed in data/splits/s12_liteplain_benign_plain.json
def liteplain_benign(ben):
    p = SPL / "s12_liteplain_benign_plain.json"
    if p.exists():
        return json.load(open(p))["ids"]
    ids = sorted(random.Random(SEED).sample(sorted(b["id"] for b in ben), len(ben) // 2))
    json.dump(dict(ids=ids, seed=SEED, n=len(ids), of=len(ben)), open(p, "w"), indent=1)
    return ids


def liteplain_rows(k, rows, atk, ben, R, groups, ag):
    return midbal_rows(k, rows, atk, ben, R, groups, ag, keep_plain=set(liteplain_benign(ben)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipes", nargs="+", default=[])
    ap.add_argument("--phase2", action="store_true")
    ap.add_argument("--sets", nargs="+", default=PHASE2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory and print counts only")
    ap.add_argument("--r-data", default=None, help="smoke only (with --limit): use this recipe data instead of s12_phase1.json R")
    ap.add_argument("--g0", nargs="*", default=None, help=f"D47: sets on base G0 (R's G part only, no VLGuard): {' '.join(G0_SETS)}")
    a = ap.parse_args()
    snapshot("s12_build")
    recs = {r["data"]: r for r in S12["phase1"]}
    todo = []
    for name in a.recipes:
        todo.append((name, lambda n=name: recipe_rows(recs[n])))
    if a.g0 is not None:
        rec = recs[json.load(open(CFG["paths"]["metrics"] / "s12_phase1.json"))["R"]["data"]]
        print("G0 = G part of recipe R:", rec["data"], "g =", rec["g"])
        atk, ben, R = load_parts()
        groups = json.load(open(SPL / "s11_benign_groups.json"))
        ag = attack_split(atk)
        G0 = g_rows(rec["g"])
        for s in a.g0 or list(G0_SETS):
            src = G0_SETS[s]
            todo.append((s, lambda src=src: list(G0) if src is None else phase2_rows(src, G0, atk, ben, R, groups, ag)))
    if a.phase2:
        if a.r_data:
            assert a.limit, "--r-data is for smoke runs only"
            rec = recs[a.r_data]
        else:
            ph = json.load(open(CFG["paths"]["metrics"] / "s12_phase1.json"))
            rec = recs[ph["R"]["data"]]
        print("recipe R data:", rec["data"])
        atk, ben, R = load_parts()
        groups = json.load(open(SPL / "s11_benign_groups.json"))
        ag = attack_split(atk)
        print("attack split: image", len(ag["image"]), "plain", len(ag["plain"]))
        Rr = recipe_rows(rec)
        for s in a.sets:
            todo.append((s, lambda s=s: phase2_rows(s, Rr, atk, ben, R, groups, ag)))
    for name, fn in todo:
        if (TS / f"{name}.json").exists() and not a.force and not a.limit:
            print(f"{name}: exists, skip")
            continue
        rows = fn()
        if a.limit:
            print(name, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            continue
        save(name, rows)


if __name__ == "__main__":
    main()
