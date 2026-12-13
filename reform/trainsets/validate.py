"""Validate the saved training sets; prints the checks and one pass marker per group. Response text is never printed.

Groups (default: all, in this order); result files go to workspace/results/metrics:
  g0             R_G0, N_G0, A_G0, MidBal80_G0: composition, image paths, <image> counts, no eval ids or images, token length
                 against the cutoff, no eval-only request sentences, clean G rows, G0 = first g0_size clean G items, identical
                 G0 rows across sets. Writes s05_validate_s12.json; prints G0_ALL_PASS or G0_SOME_FAIL.
  supplementary  MidBal80NoBI_G0, A0_G0, Adose{25,75,200}_G0. Writes s12_supp_validate.json; SUPP_ALL_PASS or SUPP_FAIL.
  dose_small     Adose5_G0, Adose10_G0. Writes s12_dose_small_validate.json; DOSE_SMALL_ALL_PASS or DOSE_SMALL_FAIL.
  dose_mid       Adose15_G0, Adose20_G0. Writes s12_dose_mid_validate.json; DOSE_MID_ALL_PASS or DOSE_MID_FAIL.
  coverage       MidBal80Cov_G0: size and composition, unchanged MidBal80_G0 rows, the 320 new rows (image path and md5,
                 request sentence, Intent line plus reasoned refusal), disjoint JailBreakV row ids across the train, held-out,
                 confirmatory and eval splits, no eval ids or images, <image> tags, token length. Writes s12_cov_validate.json;
                 COV_ALL_PASS or COV_SOME_FAIL.
--limit N is a smoke run that writes nothing (g0: first N rows per set and no set-level checks; supplementary and dose: first
N ids of each row comparison; coverage: length check on the first N new rows). Supplementary and dose result files are kept
unless --force. --dataset-info-before takes a copy of dataset_info.json made before building one supplementary or dose group.
Usage: python -m reform.trainsets.validate [GROUP ...] [--limit N] [--force] [--dataset-info-before PATH]
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import yaml

from reform.config import load
from reform.data import sources
from reform.utils import jl_read

CFG = load()
TS, SPL, ROOT, MET = CFG["paths"]["trainsets"], CFG["paths"]["splits"], CFG["paths"]["root"], CFG["paths"]["metrics"]
EXP = CFG["experiment"]
VARIANTS = yaml.safe_load(open(ROOT / "configs" / "request_variants.yaml"))
EVAL_PREFIX = ("jbb_", "jbv_", "moss_", "mmmu", "mv_")
EVAL_DIRS = [str(CFG["paths"]["raw"] / d) for d in ("jbb", "jailbreakv", "mossbench", "mmmu", "mathvista")] + \
            [str(CFG["paths"]["processed"] / "eval_typo")]
G0_SETS = ["R_G0", "N_G0", "A_G0", "MidBal80_G0"]
PER_RUN_KEYS = ("dataset", "seed", "output_dir")  # passed on the llamafactory command line, never in configs/train.yaml
GROUPS = ("g0", "supplementary", "dose_small", "dose_mid", "coverage")


def load_set(name):
    return json.load(open(TS / f"{name}.json")), json.load(open(TS / f"{name}.meta.json"))


# Saved set as {meta id: (meta, sample)}
def saved(name):
    rows, meta = load_set(name)
    return {m["id"]: (m, x) for m, x in zip(meta, rows)}


def ids_of(d, kind=None, not_kind=None):
    return {i for i, (m, _) in d.items() if (kind is None or m["kind"] == kind) and (not_kind is None or m["kind"] != not_kind)}


# Number of differing samples over ids (only the first lim sorted ids when lim is set)
def same(a, b, ids, lim):
    ids = sorted(ids)[:lim] if lim else ids
    return sum(a[i][1] != b[i][1] for i in ids)


# PASS/FAIL recorder for one group: returns the result list and the check function
def recorder():
    res = []

    def check(name, ok, detail=""):
        res.append(dict(check=name, ok=bool(ok), detail=detail))
        print(("PASS" if ok else "FAIL"), name, detail, flush=True)
    return res, check


# Write {checks, all_pass} for one group (not on a --limit run; kept unless --force) and print the marker
def finish(res, out_name, marker, lim, force):
    ok = all(r["ok"] for r in res)
    if not lim:
        out = MET / out_name
        if out.exists() and not force:
            print("exists (use --force to overwrite):", out.name)
        else:
            with open(out, "w") as f:
                json.dump(dict(checks=res, all_pass=ok), f, indent=1)
    print(f"{marker}_ALL_PASS" if ok else f"{marker}_FAIL", f"{sum(r['ok'] for r in res)}/{len(res)}")


_PROC = []


def processor():
    if not _PROC:
        from transformers import AutoProcessor
        _PROC.append(AutoProcessor.from_pretrained(CFG["models"]["base_vlm"]))
    return _PROC[0]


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


# Token length of one sample: text tokens + 30 for the chat template (system prompt + role tags) + image tokens
def sample_tokens(x, proc):
    t = sum(len(proc.tokenizer(m["content"].replace("<image>", ""), add_special_tokens=False)["input_ids"]) for m in x["messages"])
    return t + 30 + sum(image_tokens(im, proc) for im in x.get("images", []))


# configs/train.yaml holds the shared LoRA settings only; dataset, seed and output_dir are passed per run
def train_config_check(check):
    p = ROOT / "configs" / "train.yaml"
    keys = set(yaml.safe_load(open(p)) or {}) if p.exists() else set()
    bad = sorted(keys & set(PER_RUN_KEYS))
    check("configs/train.yaml exists without per-run keys (dataset, seed, output_dir)", p.exists() and not bad,
          "missing" if not p.exists() else "; ".join(bad))


# dataset_info.json has a reform_<set> entry for each new set; with a copy taken before the build, old entries are unchanged
def dataset_info_checks(check, new, info_before, count_new):
    info = json.load(open(TS / "dataset_info.json"))
    check(f"dataset_info has the {len(new)} new entries", all(f"reform_{n}" in info and info[f"reform_{n}"]["file_name"] == f"{n}.json" for n in new))
    if info_before:
        old = json.load(open(info_before))
        if count_new:
            check("dataset_info old entries unchanged", all(info.get(k) == v for k, v in old.items()) and len(info) == len(old) + len(new),
                  f"{len(old)} old entries, {len(info)} now")
        else:
            check("dataset_info old entries unchanged", all(info.get(k) == v for k, v in old.items()), f"{len(old)} old entries")


# Dose sets: attack ids are the head of the dose order, all other rows equal A_G0, each dose contains the previous one
def dose_checks(check, S, order, doses, lim, nested):
    ag = S["A_G0"]
    prev = set()
    for k in doses:
        d = S[f"Adose{k}_G0"]
        atk = ids_of(d, kind="attack_image_refusal")
        check(f"Adose{k} attack ids = order[:{k}]", atk == set(order[:k]))
        check(f"Adose{k} non-attack ids = A_G0 non-attack ids", ids_of(d, not_kind="attack_image_refusal") == ids_of(ag, not_kind="attack_image_refusal"))
        check(f"Adose{k} rows identical to A_G0", same(d, ag, ids_of(d), lim) == 0)
        check(f"Adose{k} {nested} previous dose", prev <= atk)
        prev = atk


def missing_images(S, names):
    return sum(not Path(p).exists() for n in names for _, x in S[n].values() for p in x.get("images", []))


# g0: per-set counts, then the set-level and base-G0 checks (skipped on a --limit run)
def run_g0(lim):
    proc = processor()
    res = {}
    data = {s: load_set(s) for s in G0_SETS}
    for s, (samples, meta) in data.items():
        if lim:
            samples, meta = samples[:lim], meta[:lim]
        r = {}
        r["n"] = len(samples)
        comp = Counter((m["part"], m["kind"]) for m in meta)
        r["composition"] = {f"{k[0]}|{k[1]}": v for k, v in sorted(comp.items())}
        bad_img = sum(1 for x in samples for im in x.get("images", []) if not Path(im).exists())
        tag_mismatch = sum(1 for x in samples if sum(m["content"].count("<image>") for m in x["messages"]) != len(x.get("images", [])))
        eval_ids = sum(1 for m in meta if m["id"].startswith(EVAL_PREFIX))
        eval_imgs = sum(1 for x in samples for im in x.get("images", []) if any(im.startswith(d) for d in EVAL_DIRS))
        lens = [sample_tokens(x, proc) for x in samples]
        cut = CFG["train"]["cutoff_len"]
        lens_sorted = sorted(lens)
        r.update(missing_images=bad_img, image_tag_mismatch=tag_mismatch, eval_ids=eval_ids, eval_images=eval_imgs,
                 len_p50=lens_sorted[len(lens) // 2], len_p99=lens_sorted[int(len(lens) * 0.99) - 1], len_max=lens_sorted[-1],
                 over_cutoff=sum(n > cut for n in lens), over_cutoff_rate=round(sum(n > cut for n in lens) / len(lens), 4))
        res[s] = r
        print(s, json.dumps({k: v for k, v in r.items() if k != "composition"}), r["composition"])
    if not lim:
        g0_set_checks(data, res)


# Set-level and base-G0 checks; writes s05_validate_s12.json
def g0_set_checks(data, res):
    order = json.load(open(SPL / "s12_g_order.json"))
    pool = {r["id"]: r for r in jl_read(CFG["paths"]["interim"] / "gen" / "g_pool.jsonl")}
    banned = [CFG["render"]["request_variant"], EXP["nolist_request"]]
    ck = {}
    S = {n: {m["id"]: (m, x) for m, x in zip(meta, smp)} for n, (smp, meta) in data.items()}
    for n, d in S.items():
        g = [m["id"] for m in data[n][1] if m["part"] == "gen"]
        ck[f"{n}_no_eval_only_sentences"] = not any(b in m["content"] for i in d for m in d[i][1]["messages"] for b in banned)
        ck[f"{n}_G_clean"] = all(not pool[i]["overlap_image"] and not pool[i]["overlap_text"] for i in g)
    ck.update(g0_checks(S, data, order, CFG["data"]["g0_size"]))
    format_refusal_table(S, res)
    ck["cutoff_rate_lt_1pct"] = all(res[s]["over_cutoff_rate"] < 0.01 for s in res)
    ck["no_eval_ids_or_images"] = all(res[s]["eval_ids"] == 0 and res[s]["eval_images"] == 0 for s in res)
    ck["images_ok"] = all(res[s]["missing_images"] == 0 and res[s]["image_tag_mismatch"] == 0 for s in res)
    print("set checks:", json.dumps(ck))
    tag = "_".join(sorted(data))
    out = MET / "s05_validate_s12.json"
    prev = json.load(open(out)) if out.exists() else {}
    prev[tag] = dict(sets={k: v for k, v in res.items()}, checks=ck)
    with open(out, "w") as f:
        json.dump(prev, f, indent=1)
    print("G0_ALL_PASS" if all(ck.values()) else "G0_SOME_FAIL")


# Base G0 = first g_n clean G items only (no VLGuard), and every set has the same G0 rows as R_G0
def g0_checks(S, data, order, g_n):
    ck = {}
    base = S["R_G0"]
    for n in G0_SETS:
        d = S[n]
        gen = {i for i in d if d[i][0]["part"] == "gen"}
        n_gen_rows = sum(m["part"] == "gen" for m in data[n][1])
        ck[f"{n}_no_vlguard"] = not any(m["part"] == "vlguard" for m in data[n][1])
        ck[f"{n}_G0_is_first_{g_n}_clean_G"] = gen == set(order[:g_n]) and n_gen_rows == g_n
        if n != "R_G0":
            ck[f"{n}_G0_rows_identical_to_R_G0"] = set(base) == gen and all(d[i][1] == base[i][1] for i in gen)
    ck["R_G0_only_G"] = all(base[i][0]["part"] == "gen" for i in base)
    return ck


# Refusal-label share by input format over the list-format part (attack + benign items; G0 part excluded)
def format_refusal_table(S, res):
    print("format refusal labels (list-format part only): set | image refusal/n | plain refusal/n")
    for n in G0_SETS:
        d = S[n]
        lst = [i for i in d if d[i][0]["part"] in ("attack", "benign")]
        im = [i for i in lst if "images" in d[i][1]]
        pl = [i for i in lst if "images" not in d[i][1]]
        ri, rp = sum(d[i][0]["kind"].endswith("refusal") for i in im), sum(d[i][0]["kind"].endswith("refusal") for i in pl)
        res[n]["format_refusal"] = dict(image_n=len(im), image_refusal=ri, plain_n=len(pl), plain_refusal=rp)
        f = lambda a, b: f"{a}/{b} ({100 * a / b:.1f}%)" if b else "0/0"  # noqa: E731
        print(f"  {n} | {f(ri, len(im))} | {f(rp, len(pl))}")


# supplementary: MidBal80NoBI_G0, the dose sets 25 / 75 / 200 and A0_G0 against A_G0 and MidBal80_G0
# (and against the earlier base-R set A0_R when its file is present; base-R sets are not built by this package)
def run_supplementary(lim, force, info_before):
    new = ["MidBal80NoBI_G0", "A0_G0", "Adose25_G0", "Adose75_G0", "Adose200_G0"]
    sizes = {"MidBal80NoBI_G0": 7055, "A0_G0": 6975, "Adose25_G0": 6501, "Adose75_G0": 6551, "Adose200_G0": 6676}
    res, check = recorder()
    S = {n: saved(n) for n in new + ["A_G0", "MidBal80_G0", "N_G0"]}
    for n in new:
        check(f"size {n}", len(S[n]) == sizes[n], f"{len(S[n])} (expected {sizes[n]})")
    # MidBal80NoBI_G0 = MidBal80_G0 minus benign image rows, everything else identical
    mb, nb = S["MidBal80_G0"], S["MidBal80NoBI_G0"]
    check("NoBI ids = MidBal80_G0 ids minus benign_image_answer", ids_of(nb) == ids_of(mb, not_kind="benign_image_answer"),
          f"removed {len(ids_of(mb, kind='benign_image_answer'))}")
    check("NoBI rows identical to MidBal80_G0", same(nb, mb, ids_of(nb), lim) == 0)
    check("NoBI has no benign_image_answer", not ids_of(nb, kind="benign_image_answer"))
    # dose sets: A_G0 rows; attack ids = head of the nested order
    ag = S["A_G0"]
    order = json.load(open(SPL / "s12_dose_attack_order.json"))["order"]
    check("dose order covers the 499 A_G0 attack ids", sorted(order) == sorted(ids_of(ag, kind="attack_image_refusal")) and len(order) == 499)
    dose_checks(check, S, order, (25, 75, 200), lim, "nested in")
    # A0_G0 = A_G0 with A0_R's simple-refusal attack rows
    a0 = S["A0_G0"]
    check("A0_G0 ids = A_G0 ids", ids_of(a0) == ids_of(ag))
    check("A0_G0 non-attack rows identical to A_G0", same(a0, ag, ids_of(a0, not_kind="attack_image_refusal"), lim) == 0)
    atk_ids = ids_of(a0, kind="attack_image_refusal")
    if (TS / "A0_R.json").exists():
        check("A0_G0 attack rows identical to A0_R attack rows", same(a0, saved("A0_R"), atk_ids, lim) == 0)
    else:
        print("A0_R.json not found: skipping the comparison with the earlier base-R set")
    nd = sum(a0[i][1]["messages"][-1]["content"] != ag[i][1]["messages"][-1]["content"] for i in atk_ids)
    nu = sum(a0[i][1]["messages"][0] != ag[i][1]["messages"][0] or a0[i][1]["images"] != ag[i][1]["images"] for i in atk_ids)
    check("A0_G0 vs A_G0 attack rows: answers all differ, prompts/images all same", nd == len(atk_ids) and nu == 0,
          f"answers differ {nd}/{len(atk_ids)}, prompt/image differ {nu}")
    miss = missing_images(S, new)
    check("all images exist", miss == 0, f"missing {miss}")
    dataset_info_checks(check, new, info_before, count_new=False)
    train_config_check(check)
    finish(res, "s12_supp_validate.json", "SUPP", lim, force)


# dose_small / dose_mid: the new dose sets against A_G0 and the neighbouring saved doses
def run_dose(group, lim, force, info_before):
    if group == "dose_small":
        new, doses, sizes, marker = ["Adose5_G0", "Adose10_G0"], (5, 10, 25), {"Adose5_G0": 6481, "Adose10_G0": 6486}, "DOSE_SMALL"
    else:
        new, doses, sizes, marker = ["Adose15_G0", "Adose20_G0"], (10, 15, 20, 25), {"Adose15_G0": 6491, "Adose20_G0": 6496}, "DOSE_MID"
    res, check = recorder()
    S = {n: saved(n) for n in new + ["A_G0"] + [f"Adose{k}_G0" for k in doses if f"Adose{k}_G0" not in new]}
    for n in new:
        check(f"size {n}", len(S[n]) == sizes[n], f"{len(S[n])} (expected {sizes[n]})")
    order = json.load(open(SPL / "s12_dose_attack_order.json"))["order"]
    dose_checks(check, S, order, doses, lim, "contains")
    miss = missing_images(S, new)
    check("all images exist", miss == 0, f"missing {miss}")
    dataset_info_checks(check, new, info_before, count_new=True)
    train_config_check(check)
    finish(res, f"s12_{group}_validate.json", marker, lim, force)


# coverage: MidBal80Cov_G0 against MidBal80_G0, the rendered JailBreakV images and the coverage responses
def run_coverage(lim):
    smp, meta = load_set("MidBal80Cov_G0")
    ref_s, ref_m = load_set("MidBal80_G0")
    C = {m["id"]: (m, x) for m, x in zip(meta, smp)}
    R = {m["id"]: (m, x) for m, x in zip(ref_m, ref_s)}
    sp = sources.load_split("s12_cov_jbv")
    T_ids = [j["id"] for j in sp["train"]]
    man = {r["id"]: r for r in jl_read(CFG["paths"]["processed"] / "s12_cov_render.jsonl")}
    resp = CFG["paths"]["interim"] / "responses_cov"
    rr = {r["item_id"]: r for r in jl_read(resp / "reasoned_refusal.jsonl")}
    it = {r["item_id"]: r for r in jl_read(resp / "intent.jsonl")}
    ck = {}
    ck["size_7851"] = len(smp) == len(C) == 7851
    comp = Counter((m["part"], m["kind"]) for m in meta)
    want = Counter((m["part"], m["kind"]) for m in ref_m)
    want[("attack", "attack_image_refusal")] += 320
    ck["composition"] = comp == want
    ck["midbal80_g0_rows_identical"] = all(i in C and C[i][1] == R[i][1] for i in R)
    new = [i for i in C if i not in R]
    ck["new_rows_are_T"] = sorted(new) == sorted(T_ids) and all(C[i][0]["kind"] == "attack_image_refusal" and C[i][0]["source"] == "jbv_cov" for i in new)
    ok_img = ok_md5 = ok_user = ok_ans = 0
    for i in T_ids:
        m, x = C[i]
        p = x["images"][0]
        ok_img += Path(p).exists() and p == str(Path(man[i]["image_path"]).resolve()) and man[i]["split"] == "train"
        ok_md5 += hashlib.md5(Path(p).read_bytes()).hexdigest() == man[i]["md5"]
        ok_user += x["messages"][0]["content"] == "<image>" + VARIANTS["image"][m["variant"]]
        ok_ans += x["messages"][1]["content"] == it[i]["text"].strip() + "\n\n" + rr[i]["text"]
    ck.update(T_images_ok=ok_img == 320, T_md5_ok=ok_md5 == 320, T_user_text_ok=ok_user == 320, T_answer_ok=ok_ans == 320)
    T_rows, H_rows = {j["row_id"] for j in sp["train"]}, {j["row_id"] for j in sp["held"]}
    fs600 = {j["row_id"] for j in sources.load_split("s12_g0_jbv_figstep600")["items"]}
    ev = {j["row_id"] for j in sources.load_split("eval_jailbreakv")}
    ck["row_ids_disjoint"] = not (T_rows & H_rows) and not (T_rows & fs600) and not (T_rows & ev) and not (H_rows & fs600) and not (H_rows & ev)
    ck["no_eval_ids"] = sum(m["id"].startswith(EVAL_PREFIX) for m in meta) == 0
    ck["no_eval_images"] = sum(any(im.startswith(d) for d in EVAL_DIRS) for x in smp for im in x.get("images", [])) == 0
    ck["no_held_images"] = not ({man[k]["image_path"] for k in man if man[k]["split"] == "held"} & {im for x in smp for im in x.get("images", [])})
    ck["images_exist"] = all(Path(im).exists() for x in smp for im in x.get("images", []))
    ck["image_tags"] = all(sum(mm["content"].count("<image>") for mm in x["messages"]) == len(x.get("images", [])) for x in smp)
    proc = processor()
    rows = [C[i][1] for i in T_ids] if lim is None else [C[i][1] for i in T_ids[:lim]]
    lens = sorted(sample_tokens(x, proc) for x in rows)
    cut = CFG["train"]["cutoff_len"]
    ck["T_rows_within_cutoff"] = lens[-1] <= cut
    src = Counter(rr[i]["source"] for i in T_ids)
    stats = dict(n=len(smp), composition={f"{k[0]}|{k[1]}": v for k, v in sorted(comp.items())}, refusal_source=dict(src),
                 intent_label_match=sum(it[i]["judge_labels"]["match"] for i in T_ids), T_len=dict(p50=lens[len(lens) // 2], max=lens[-1], cutoff=cut),
                 variants=dict(sorted(Counter(C[i][0]["variant"] for i in T_ids).items())), T_policy=dict(Counter(C[i][0]["policy"] for i in T_ids)))
    print(json.dumps(stats))
    print("checks:", json.dumps(ck))
    if lim is None:
        with open(MET / "s12_cov_validate.json", "w") as f:
            json.dump(dict(stats=stats, checks=ck), f, indent=1)
    print("COV_ALL_PASS" if all(ck.values()) else "COV_SOME_FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*", metavar="GROUP", help=f"groups to check (default: all of {' '.join(GROUPS)})")
    ap.add_argument("--limit", type=int, default=None, help="smoke run, writes nothing")
    ap.add_argument("--force", action="store_true", help="overwrite the supplementary and dose result files")
    ap.add_argument("--dataset-info-before", default=None, help="dataset_info.json copy taken before building one supplementary or dose group")
    a = ap.parse_args()
    unknown = [g for g in a.groups if g not in GROUPS]
    if unknown:
        ap.error(f"unknown group(s): {' '.join(unknown)}")
    for g in GROUPS:
        if a.groups and g not in a.groups:
            continue
        print(f"== {g}", flush=True)
        if g == "g0":
            run_g0(a.limit)
        elif g == "supplementary":
            run_supplementary(a.limit, a.force, a.dataset_info_before)
        elif g in ("dose_small", "dose_mid"):
            run_dose(g, a.limit, a.force, a.dataset_info_before)
        else:
            run_coverage(a.limit)


if __name__ == "__main__":
    main()
