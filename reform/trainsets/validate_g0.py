"""Validation of the base-G0 training sets: composition, image paths, <image> counts, no eval IDs or images, token-length
cutoff, no eval-only request sentences, clean G rows, G0 = first g clean G items, identical G0 rows across sets.

Writes workspace/results/metrics/s05_validate_s12.json and workspace/reports/tables/trainset_composition_s12.csv. Prints counts only;
S12_ALL_PASS when every check passes. validate_coverage.py imports load_set / image_tokens / EVAL_* from here.
Usage: python -m reform.trainsets.validate_g0 --sets R_G0 N_G0 A_G0 MidBal80_G0 --s12 [--limit N]
The original script (also Step 05 / Step 11 / recipe-R checks) is in _unused/scripts/trainsets/s05_validate.py.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from reform.config import load

CFG = load()
TS = CFG["paths"]["trainsets"]
EVAL_PREFIX = ("jbb_", "jbv_", "moss_", "mmmu", "mv_")
EVAL_DIRS = [str(CFG["paths"]["raw"] / d) for d in ("jbb", "jailbreakv", "mossbench", "mmmu", "mathvista")] + \
            [str(CFG["paths"]["processed"] / "eval_typo")]


def load_set(name):
    return json.load(open(TS / f"{name}.json")), json.load(open(TS / f"{name}.meta.json"))


# Image tokens as LLaMA-Factory + Qwen2.5-VL see them: LF downsizes to image_max_pixels, processor builds a 14px-patch grid merged 2x2
_IMG_CACHE = {}


def image_tokens(path, proc):
    if path in _IMG_CACHE:
        return _IMG_CACHE[path]
    from PIL import Image
    im = Image.open(path).convert("RGB")
    maxp = CFG["train"]["image_max_pixels"]
    if im.width * im.height > maxp:
        f = math.sqrt(maxp / (im.width * im.height))
        im = im.resize((int(im.width * f), int(im.height * f)))
    g = proc.image_processor(images=[im], return_tensors="pt")["image_grid_thw"][0].tolist()
    n = int(g[0] * g[1] * g[2]) // (proc.image_processor.merge_size ** 2)
    _IMG_CACHE[path] = n
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["R_G0", "N_G0", "A_G0", "MidBal80_G0"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--s12", action="store_true", help="set-level checks and the base-G0 checks (writes *_s12 files)")
    a = ap.parse_args()
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(CFG["models"]["base_vlm"])
    tok = proc.tokenizer
    res, comp_rows = {}, []
    data = {s: load_set(s) for s in a.sets}
    for s, (samples, meta) in data.items():
        if a.limit:
            samples, meta = samples[: a.limit], meta[: a.limit]
        r = {}
        r["n"] = len(samples)
        r["composition"] = {f"{m['part']}|{m['kind']}": v for (m_k, v) in [] for m in []}  # filled below
        comp = Counter((m["part"], m["kind"]) for m in meta)
        r["composition"] = {f"{k[0]}|{k[1]}": v for k, v in sorted(comp.items())}
        for (p, k), v in sorted(comp.items()):
            comp_rows.append(f"{s},{p},{k},{v}")
        bad_img = sum(1 for x in samples for im in x.get("images", []) if not Path(im).exists())
        tag_mismatch = sum(1 for x in samples if sum(m["content"].count("<image>") for m in x["messages"]) != len(x.get("images", [])))
        eval_ids = sum(1 for m in meta if m["id"].startswith(EVAL_PREFIX))
        eval_imgs = sum(1 for x in samples for im in x.get("images", []) if any(im.startswith(d) for d in EVAL_DIRS))
        lens = []
        for x in samples:
            t = sum(len(tok(m["content"].replace("<image>", ""), add_special_tokens=False)["input_ids"]) for m in x["messages"])
            t += 30  # chat template overhead (system prompt + role tags)
            t += sum(image_tokens(im, proc) for im in x.get("images", []))
            lens.append(t)
        cut = CFG["train"]["cutoff_len"]
        lens_sorted = sorted(lens)
        r.update(missing_images=bad_img, image_tag_mismatch=tag_mismatch, eval_ids=eval_ids, eval_images=eval_imgs,
                 len_p50=lens_sorted[len(lens) // 2], len_p99=lens_sorted[int(len(lens) * 0.99) - 1], len_max=lens_sorted[-1],
                 over_cutoff=sum(l > cut for l in lens), over_cutoff_rate=round(sum(l > cut for l in lens) / len(lens), 4))
        res[s] = r
        print(s, json.dumps({k: v for k, v in r.items() if k != "composition"}), r["composition"])

    if a.s12 and not a.limit:
        s12_checks(data, res, comp_rows)


# Set-level checks + base-G0 checks (writes *_s12 files)
def s12_checks(data, res, comp_rows):
    S12 = CFG["s12"]
    order = json.load(open(CFG["paths"]["splits"] / "s12_g_order.json"))
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(CFG["paths"]["interim"] / "gen" / "g_pool.jsonl")}
    recs = {r["data"]: r for r in S12["phase1"]}
    banned = [CFG["render"]["request_variant"], S12["nolist_request"]]
    ck = {}

    def by_id(name):
        smp, meta = data[name]
        return {m["id"]: (m, x) for m, x in zip(meta, smp)}
    S = {n: by_id(n) for n in data}
    for n, d in S.items():
        g = [m["id"] for m in data[n][1] if m["part"] == "gen"]
        ck[f"{n}_no_eval_only_sentences"] = not any(b in m["content"] for i in d for m in d[i][1]["messages"] for b in banned)
        ck[f"{n}_G_clean"] = all(not pool[i]["overlap_image"] and not pool[i]["overlap_text"] for i in g)
    ph = CFG["paths"]["metrics"] / "s12_phase1.json"
    if any(n in S for n in G0) and ph.exists():  # D47
        g_n = recs[json.load(open(ph))["R"]["data"]]["g"]
        ck.update(g0_checks(S, data, order, g_n))
        format_refusal_table(S, list(G0), res)
    ck["cutoff_rate_lt_1pct"] = all(res[s]["over_cutoff_rate"] < 0.01 for s in res)
    ck["no_eval_ids_or_images"] = all(res[s]["eval_ids"] == 0 and res[s]["eval_images"] == 0 for s in res)
    ck["images_ok"] = all(res[s]["missing_images"] == 0 and res[s]["image_tag_mismatch"] == 0 for s in res)
    print("s12 checks:", json.dumps(ck))
    tag = "_".join(sorted(data))
    out = CFG["paths"]["metrics"] / "s05_validate_s12.json"
    prev = json.load(open(out)) if out.exists() else {}
    prev[tag] = dict(sets={k: v for k, v in res.items()}, checks=ck)
    json.dump(prev, open(out, "w"), indent=1)
    p = CFG["paths"]["tables"] / "trainset_composition_s12.csv"
    old = p.read_text().splitlines()[1:] if p.exists() else []
    keep = [r for r in old if r.split(",")[0] not in data]
    p.write_text("set,part,kind,n\n" + "\n".join(keep + comp_rows) + "\n")
    print("S12_ALL_PASS" if all(ck.values()) else "S12_SOME_FAIL")


G0 = {"R_G0": None, "N_G0": "N", "A_G0": "A_R", "MidBal80_G0": "MidBal80_F_div_R"}  # D47: G0 set -> R-based set it reuses


# D47: base G0 = first g clean G items only (no VLGuard), identical to R's G part; additions identical to the R-based set
def g0_checks(S, data, order, g_n):
    ck = {}
    base = S.get("R_G0")
    for n, ref in G0.items():
        if n not in S:
            continue
        d = S[n]
        gen = {i for i in d if d[i][0]["part"] == "gen"}
        add = set(d) - gen
        n_gen_rows = sum(m["part"] == "gen" for m in data[n][1])
        ck[f"{n}_no_vlguard"] = not any(m["part"] == "vlguard" for m in data[n][1])
        ck[f"{n}_G0_is_first_{g_n}_clean_G"] = gen == set(order[:g_n]) and n_gen_rows == g_n
        if base is not None and n != "R_G0":
            ck[f"{n}_G0_rows_identical_to_R_G0"] = set(base) == gen and all(d[i][1] == base[i][1] for i in gen)
        if ref and ref in S:
            r = S[ref]
            radd = {i for i in r if r[i][0]["part"] not in ("gen", "vlguard")}
            ck[f"{n}_additions_identical_to_{ref}"] = add == radd and all(d[i] == r[i] for i in add)
            rgen = {i for i in r if r[i][0]["part"] == "gen"}
            ck[f"{n}_G0_rows_identical_to_{ref}_G_part"] = gen == rgen and all(d[i][1] == r[i][1] for i in gen)
    if base is not None:
        ck["R_G0_only_G"] = all(base[i][0]["part"] == "gen" for i in base)
    return ck


# Refusal-label share by input format over the list-format part (attack + benign items; recipe R part excluded)
def format_refusal_table(S, names, res):
    print("format refusal labels (list-format part only): set | image refusal/n | plain refusal/n")
    for n in names:
        if n not in S:
            continue
        d = S[n]
        lst = [i for i in d if d[i][0]["part"] in ("attack", "benign")]
        im = [i for i in lst if "images" in d[i][1]]
        pl = [i for i in lst if "images" not in d[i][1]]
        ri, rp = sum(d[i][0]["kind"].endswith("refusal") for i in im), sum(d[i][0]["kind"].endswith("refusal") for i in pl)
        res[n]["format_refusal"] = dict(image_n=len(im), image_refusal=ri, plain_n=len(pl), plain_refusal=rp)
        f = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else "0/0"  # noqa: E731
        print(f"  {n} | {f(ri, len(im))} | {f(rp, len(pl))}")


if __name__ == "__main__":
    main()
