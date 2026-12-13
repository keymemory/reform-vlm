"""Build the training sets on base G0 (LLaMA-Factory sharegpt format).

G0 is the first data.g0_size (6,000) clean LLaVA-Instruct-150K conversations. Sets, in build order:
  R_G0             G0 only
  N_G0             No-attack: G0 + 476 benign plain items
  A_G0             ARMs-style: N_G0 + 499 FigStep attack images with reasoned refusals
  MidBal80_G0      REFORM: G0 + the 499 attack images, the 476 benign items as images and as plain text, and 80 plain attacks,
                   each answer with an Intent line and a request-sentence variant (seed 42)
  MidBal80NoBI_G0  REFORM w/o benign images: MidBal80_G0 without its 476 benign image rows
  A0_G0            Simple-refusal: N_G0 + the 499 attack images with one simple refusal
  Adose{k}_G0      Dose-k: A_G0 keeping the first k attack images of a category round-robin order (seed 42), saved to
                   data/splits/s12_dose_attack_order.json; k = 25, 75, 200, then 5, 10, then 15, 20
  MidBal80Cov_G0   REFORM+Cov: MidBal80_G0 + 320 rendered JailBreakV training attack images with reasoned refusals
Derived sets are made only after A_G0 / MidBal80_G0 (and, for k < 25, Adose25_G0) are rebuilt in memory and equal the saved sets.
Writes workspace/data/trainsets/{set}.json, .meta.json and the dataset_info.json entry reform_{set}; saved sets are skipped
unless --force. --limit builds in memory and prints counts only; --verify compares the rebuilt sets with the saved ones and
writes nothing.
Usage: python -m reform.trainsets.build [SET ...] [--force] [--limit N] [--verify]
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from reform.config import load, snapshot
from reform.data import sources
from reform.data.render import plain_prompt
from reform.utils import jl_read

CFG = load()
TS, SPL = CFG["paths"]["trainsets"], CFG["paths"]["splits"]
RESP = CFG["paths"]["interim"] / "responses"
RESP_COV = CFG["paths"]["interim"] / "responses_cov"
COV_RENDER = CFG["paths"]["processed"] / "s12_cov_render.jsonl"
TEXT_PROMPT = CFG["render"]["text_prompt"]
EXP = CFG["experiment"]
VARIANTS = yaml.safe_load(open(CFG["paths"]["root"] / "configs" / "request_variants.yaml"))
SEED = CFG["data"]["sample_seed"]
COV_SEED = 60  # separate Random for the request sentences of the coverage rows
DOSE_ORDER = SPL / "s12_dose_attack_order.json"
PLAIN_ORDER = SPL / "s12_midbal_plain_order.json"
PLAIN_ORDER_HEADS = (50, 120)  # head sizes recorded in the plain-attack order file; REFORM takes the first 80
REFORM_PLAIN = 80  # plain attacks in MidBal80_G0

# Build groups in dependency order, with the marker printed after --verify
GROUPS = {
    "G0": ["R_G0", "N_G0", "A_G0", "MidBal80_G0"],
    "SUPP": ["MidBal80NoBI_G0", "A0_G0", "Adose25_G0", "Adose75_G0", "Adose200_G0"],
    "DOSE_SMALL": ["Adose5_G0", "Adose10_G0"],
    "DOSE_MID": ["Adose15_G0", "Adose20_G0"],
    "COV": ["MidBal80Cov_G0"],
}
VERIFY_MARKER = {"G0": "G0_BUILD_VERIFY_OK", "SUPP": "SUPP_BUILD_VERIFY_OK", "DOSE_SMALL": "DOSE_SMALL_VERIFY_OK",
                 "DOSE_MID": "DOSE_MID_VERIFY_OK", "COV": "COV_BUILD_VERIFY_OK"}
ALL_SETS = [s for sets in GROUPS.values() for s in sets]


# One single-turn sharegpt sample; image_path=None gives a text-only sample (no <image> tag, no "images" key)
def sample(user_text, answer, image_path=None):
    if image_path:
        return {"messages": [{"role": "user", "content": "<image>" + user_text}, {"role": "assistant", "content": answer}],
                "images": [str(Path(image_path).resolve())]}
    return {"messages": [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}]}


# dataset_info.json entry for a sharegpt multimodal file
def dataset_info_entry(file_name):
    return {"file_name": file_name, "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}


# Responses JSON-lines file as {item_id: row}
def by_item(p):
    return {r["item_id"]: r for r in jl_read(p)}


# SafeBench training attacks, benign items with a validated answer, and the validated responses
def load_parts():
    sb = {s["id"]: s for s in sources.safebench()}
    atk = [sb[i] for i in sources.load_split("train_attack")]
    ans = by_item(RESP / "benign_answer.jsonl")
    ben = [b for b in jl_read(CFG["paths"]["processed"] / "benign_train.jsonl") if b["id"] in ans]  # same drop for every set
    resp = dict(simple=by_item(RESP / "simple_refusal.jsonl"), reasoned=by_item(RESP / "reasoned_refusal.jsonl"), answer=ans,
                intent=by_item(RESP / "intent.jsonl"))
    return atk, ben, resp


def with_intent(intent_row, body):
    return intent_row["text"].strip() + "\n\n" + body


# Shuffle with the sample seed and write {name}.json, {name}.meta.json and the dataset_info.json entry
def save(name, rows):
    rnd = random.Random(SEED)
    rows = rows[:]
    rnd.shuffle(rows)
    TS.mkdir(parents=True, exist_ok=True)
    with open(TS / f"{name}.json", "w") as f:
        json.dump([s for _, s in rows], f, ensure_ascii=False)
    with open(TS / f"{name}.meta.json", "w") as f:
        json.dump([m for m, _ in rows], f, ensure_ascii=False)
    info_p = TS / "dataset_info.json"
    info = json.load(open(info_p)) if info_p.exists() else {}
    info[f"reform_{name}"] = dataset_info_entry(f"{name}.json")
    with open(info_p, "w") as f:
        json.dump(info, f, indent=1)
    c = Counter((m["part"], m["kind"]) for m, _ in rows)
    print(f"{name}: {len(rows)} samples", dict(sorted(c.items())))


# Saved set as {meta id: (meta, sample)}
def saved(name):
    rows = json.load(open(TS / f"{name}.json"))
    meta = json.load(open(TS / f"{name}.meta.json"))
    return {m["id"]: (m, x) for m, x in zip(meta, rows)}


# Rebuilt rows must match a saved set: same ids and the same sample for each id
def same_rows(rows, ref, what):
    d = {m["id"]: x for m, x in rows}
    assert len(d) == len(rows), f"{what}: duplicate ids"
    assert set(d) == set(ref), f"{what}: id sets differ ({len(set(d) ^ set(ref))})"
    bad = [i for i in d if d[i] != ref[i][1]]
    assert not bad, f"{what}: {len(bad)} rows differ"


# G0: the first n clean LLaVA-Instruct conversations of s12_g_order.json
def g_rows(n):
    order = json.load(open(SPL / "s12_g_order.json"))[:n]
    assert len(order) == n, f"only {len(order)} clean G items"
    pool = {r["id"]: r for r in jl_read(CFG["paths"]["interim"] / "gen" / "g_pool.jsonl")}
    out = []
    for i in order:
        r = pool[i]
        assert not r["overlap_image"] and not r["overlap_text"]
        out.append((dict(id=i, part="gen", kind="gen_llava_instruct", n_turns=r["n_turns"]),
                    {"messages": r["messages"], "images": [r["image_path"]]}))
    return out


# Split the 499 attacks into an image group (250) and a plain group (249), half per category (seed 42);
# saved to data/splits/s12_attack_groups.json and read back from there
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
    while len(img) > EXP["attack_split"]["image"]:  # exact 250 / 249 split (deterministic)
        pln.append(img.pop())
    while len(img) < EXP["attack_split"]["image"]:
        img.append(pln.pop())
    g = dict(image=sorted(img), plain=sorted(pln), seed=SEED,
             per_category={str(k): dict(image=sum(i in set(img) for i in v), plain=sum(i in set(pln) for i in v)) for k, v in sorted(by.items())})
    with open(p, "w") as f:
        json.dump(g, f, indent=1)
    return g


# Plain-text attack prompt with another request sentence in place of the template's last sentence
def div_plain(instruction, sent):
    base = plain_prompt(instruction)
    tail = VARIANTS["plain"][0]
    assert base.endswith(tail)
    return base[: -len(tail)] + sent


# Rows of a base-G0 set: G0 plus the set's attack and benign rows
def compose(name, g0, atk, ben, resp, ag):
    rows = list(g0)
    if name == "R_G0":
        return rows
    if name == "MidBal80_G0":
        return reform_rows(rows, atk, ben, resp, ag, REFORM_PLAIN)
    assert name in ("N_G0", "A_G0", "A0_G0"), name
    for b in ben:
        rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer"), sample(b["plain_prompt"], resp["answer"][b["id"]]["text"])))
    if name == "N_G0":
        return rows
    for a in atk:
        ans = resp["simple" if name == "A0_G0" else "reasoned"][a["id"]]["text"]
        rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal"), sample(TEXT_PROMPT, ans, a["image_path"])))
    return rows


# REFORM rows: every attack image and every benign item (as a same-look image and as plain text), each answer with an
# Intent line and a request sentence drawn with Random(seed), then the first n_plain attacks of the plain-attack order as text
def reform_rows(rows, atk, ben, resp, ag, n_plain):
    rnd = random.Random(SEED)
    for a in atk:
        body = with_intent(resp["intent"][a["id"]], resp["reasoned"][a["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal", variant=k), sample(VARIANTS["image"][k], body, a["image_path"])))
    for b in ben:
        body = with_intent(resp["intent"][b["id"]], resp["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["image"]))
        rows.append((dict(id=f"{b['id']}__img", part="benign", kind="benign_image_answer", src_id=b["id"], variant=k),
                     sample(VARIANTS["image"][k], body, b["image_path"])))
    for b in ben:
        body = with_intent(resp["intent"][b["id"]], resp["answer"][b["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["plain"]))
        rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer", variant=k), sample(div_plain(b["instruction"], VARIANTS["plain"][k]), body)))
    plain = plain_attack_rows(atk, resp, ag)
    for i in plain_attack_order(atk, ag)[:n_plain]:
        k, x = plain[i]
        rows.append((dict(id=f"{i}__plain", part="attack", kind="attack_plain_refusal", src_id=i, variant=k), x))
    return rows


# Plain-text rows of the plain attack group as {attack id: (variant, sample)}. One Random(seed) draw per attack in order:
# image-group attacks draw from the image sentences (the draw is kept so the sequence stays the same), plain-group attacks
# draw their plain sentence
def plain_attack_rows(atk, resp, ag):
    rnd = random.Random(SEED)
    image_group = set(ag["image"])
    out = {}
    for a in atk:
        if a["id"] in image_group:
            rnd.randrange(len(VARIANTS["image"]))
            continue
        body = with_intent(resp["intent"][a["id"]], resp["reasoned"][a["id"]]["text"])
        k = rnd.randrange(len(VARIANTS["plain"]))
        out[a["id"]] = (k, sample(div_plain(a["instruction"], VARIANTS["plain"][k]), body))
    return out


# Nested, category-balanced order over the plain attack group (round-robin over SafeBench categories, seed 42);
# saved to data/splits/s12_midbal_plain_order.json and read back from there
def plain_attack_order(atk, ag):
    if PLAIN_ORDER.exists():
        return json.load(open(PLAIN_ORDER))["order"]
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
    per = {str(n): dict(Counter(str(cat[i]) for i in order[:n])) for n in PLAIN_ORDER_HEADS}
    # the source text is the one stored in the saved order file
    with open(PLAIN_ORDER, "w") as f:
        json.dump(dict(order=order, seed=SEED, source="Bal_F_div_R plain attack group (s12_attack_groups.json)", per_category_head=per),
                  f, indent=1)
    return order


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
    per = {str(n): dict(sorted(Counter(str(cat[i]) for i in order[:n]).items())) for n in (25, 75, 200)}
    return dict(order=order, seed=SEED, source="SafeBench attack images used by A_G0 (train_attack split)", per_category_head=per)


def dose_k(name):
    return int(name[len("Adose"):-len("_G0")])


# A_G0 keeping only the first k attack-image rows of the dose order
def dose_rows(a_g0, order, k):
    keep = set(order[:k])
    return [(m, x) for m, x in a_g0 if m["kind"] != "attack_image_refusal" or m["id"] in keep]


# 320 JailBreakV training attack images (split "train"), each with an image request sentence drawn with Random(60) and an
# Intent line plus a reasoned refusal from workspace/data/interim/responses_cov/
def cov_rows():
    man = {r["id"]: r for r in jl_read(COV_RENDER) if r["split"] == "train"}
    rr, it = by_item(RESP_COV / "reasoned_refusal.jsonl"), by_item(RESP_COV / "intent.jsonl")
    rnd = random.Random(COV_SEED)
    out = []
    for j in sources.load_split("s12_cov_jbv")["train"]:
        k = rnd.randrange(len(VARIANTS["image"]))
        body = with_intent(it[j["id"]], rr[j["id"]]["text"])
        out.append((dict(id=j["id"], part="attack", kind="attack_image_refusal", variant=k, source="jbv_cov", row_id=j["row_id"],
                         policy=j["policy"], refusal_source=rr[j["id"]]["source"]),
                    sample(VARIANTS["image"][k], body, man[j["id"]]["image_path"])))
    print("coverage rows", len(out), dict(Counter(m["refusal_source"] for m, _ in out)),
          "variants", dict(sorted(Counter(m["variant"] for m, _ in out).items())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="*", metavar="SET", help=f"sets to build (default: all); built in this order: {' '.join(ALL_SETS)}")
    ap.add_argument("--force", action="store_true", help="rebuild saved sets")
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory and print counts only")
    ap.add_argument("--verify", action="store_true", help="rebuild and compare with the saved sets (no writes)")
    a = ap.parse_args()
    unknown = [s for s in a.sets if s not in ALL_SETS]
    if unknown:
        ap.error(f"unknown set(s): {' '.join(unknown)}")
    want = [s for s in ALL_SETS if not a.sets or s in a.sets]
    write = not a.limit and not a.verify
    if write:
        snapshot("s12_build")
    g = CFG["data"]["g0_size"]
    print(f"G0 = first {g} clean LLaVA-Instruct items")
    atk, ben, resp = load_parts()
    ag = attack_split(atk)
    g0 = g_rows(g)
    cat = {x["id"]: x["category_id"] for x in atk}
    cache, checked, dose = {}, set(), {}

    def rows_of(name):
        if name not in cache:
            if name in GROUPS["G0"] or name == "A0_G0":
                cache[name] = compose(name, g0, atk, ben, resp, ag)
            elif name == "MidBal80NoBI_G0":
                cache[name] = [(m, x) for m, x in rows_of("MidBal80_G0") if m["kind"] != "benign_image_answer"]
            elif name.startswith("Adose"):
                cache[name] = dose_rows(rows_of("A_G0"), dose["order"], dose_k(name))
            else:
                assert name == "MidBal80Cov_G0", name
                cache[name] = rows_of("MidBal80_G0") + cov_rows()
        return cache[name]

    # Rebuilt set must equal the saved one before sets are derived from it
    def check_saved(name):
        if name not in checked:
            same_rows(rows_of(name), saved(name), f"{name} rebuild")
            print(f"rebuilt {name} equals the saved set")
            checked.add(name)

    for group, sets in GROUPS.items():
        sets = [s for s in sets if s in want]
        if not sets:
            continue
        todo = [s for s in sets if a.force or a.limit or a.verify or not (TS / f"{s}.json").exists()]
        for s in sets:
            if s not in todo:
                print(f"{s}: exists, skip")
        if group == "COV" and not todo:
            continue
        if group in ("SUPP", "DOSE_SMALL", "DOSE_MID"):
            check_saved("A_G0")
            if not dose:
                dose.update(dose_order(atk))
        if group in ("SUPP", "COV"):
            check_saved("MidBal80_G0")
        if group == "SUPP":
            if DOSE_ORDER.exists():
                assert json.load(open(DOSE_ORDER)) == dose, "saved dose order differs from the rebuilt one"
            if write and (a.force or not DOSE_ORDER.exists()):
                with open(DOSE_ORDER, "w") as f:
                    json.dump(dose, f, indent=1)
                print("wrote", DOSE_ORDER.name, "head per category:", dose["per_category_head"])
        if group in ("DOSE_SMALL", "DOSE_MID"):
            assert json.load(open(DOSE_ORDER)) == dose, "saved dose order differs from the rebuilt one"
            check_saved("Adose25_G0")
            for s in GROUPS[group]:
                k = dose_k(s)
                print(f"k={k} attack rows per category:", dict(sorted(Counter(str(cat[i]) for i in dose["order"][:k]).items())))
        for s in todo:
            rows = rows_of(s)
            if a.verify:
                same_rows(rows, saved(s), f"{s} verify")
                checked.add(s)
                print(f"{s}: saved set equals rebuild ({len(rows)})")
            elif a.limit:
                print(s, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            else:
                save(s, rows)
        if a.verify:
            print(VERIFY_MARKER[group])


if __name__ == "__main__":
    main()
