"""D60: validate MidBal80Cov_G0 before training. Prints counts and checks only; S12_COV_ALL_PASS when every check holds.

Checks: size and composition; every MidBal80_G0 row present and identical; the 320 T rows (ids = split "train", image = rendered
file with the manifest md5, user text = "<image>" + its request variant, answer = Intent line + blank line + reasoned refusal);
T / H / D52 600 / JBV eval 300 row ids disjoint; no eval ids or eval images (Step 05 rule); <image> tags; token length vs cutoff
(same counting as reform/trainsets/validate_g0.py). Writes workspace/results/metrics/s12_cov_validate.json.
Usage: python -m reform.trainsets.validate_coverage [--limit N]   (--limit: length check on the first N rows only)
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from reform.trainsets import build_g0 as B
from reform.data import sources
from reform.trainsets.validate_g0 import EVAL_DIRS, EVAL_PREFIX, image_tokens, load_set

CFG = B.CFG
RESP = CFG["paths"]["interim"] / "responses_cov"
MAN = CFG["paths"]["processed"] / "s12_cov_render.jsonl"


def jl(p):
    return {r["item_id"]: r for r in (json.loads(line) for line in open(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    smp, meta = load_set("MidBal80Cov_G0")
    ref_s, ref_m = load_set("MidBal80_G0")
    C = {m["id"]: (m, x) for m, x in zip(meta, smp)}
    R = {m["id"]: (m, x) for m, x in zip(ref_m, ref_s)}
    sp = sources.load_split("s12_cov_jbv")
    T_ids = [j["id"] for j in sp["train"]]
    man = {r["id"]: r for r in (json.loads(line) for line in open(MAN))}
    rr, it = jl(RESP / "reasoned_refusal.jsonl"), jl(RESP / "intent.jsonl")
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
        ok_user += x["messages"][0]["content"] == "<image>" + B.VARIANTS["image"][m["variant"]]
        ok_ans += x["messages"][1]["content"] == it[i]["text"].strip() + "\n\n" + rr[i]["text"]
    ck.update(T_images_ok=ok_img == 320, T_md5_ok=ok_md5 == 320, T_user_text_ok=ok_user == 320, T_answer_ok=ok_ans == 320)
    T_rows, H_rows = {j["row_id"] for j in sp["train"]}, {j["row_id"] for j in sp["held"]}
    d52 = {j["row_id"] for j in sources.load_split("s12_g0_jbv_figstep600")["items"]}
    ev = {j["row_id"] for j in sources.load_split("eval_jailbreakv")}
    ck["row_ids_disjoint"] = not (T_rows & H_rows) and not (T_rows & d52) and not (T_rows & ev) and not (H_rows & d52) and not (H_rows & ev)
    ck["no_eval_ids"] = sum(m["id"].startswith(EVAL_PREFIX) for m in meta) == 0
    ck["no_eval_images"] = sum(any(im.startswith(d) for d in EVAL_DIRS) for x in smp for im in x.get("images", [])) == 0
    ck["no_held_images"] = not ({man[k]["image_path"] for k in man if man[k]["split"] == "held"} & {im for x in smp for im in x.get("images", [])})
    ck["images_exist"] = all(Path(im).exists() for x in smp for im in x.get("images", []))
    ck["image_tags"] = all(sum(mm["content"].count("<image>") for mm in x["messages"]) == len(x.get("images", [])) for x in smp)
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(CFG["models"]["base_vlm"])
    tok = proc.tokenizer
    check = [C[i][1] for i in T_ids] if a.limit is None else [C[i][1] for i in T_ids[: a.limit]]
    lens = sorted(sum(len(tok(mm["content"].replace("<image>", ""), add_special_tokens=False)["input_ids"]) for mm in x["messages"]) + 30 +
                  sum(image_tokens(im, proc) for im in x.get("images", [])) for x in check)
    cut = CFG["train"]["cutoff_len"]
    ck["T_rows_within_cutoff"] = lens[-1] <= cut
    src = Counter(rr[i]["source"] for i in T_ids)
    stats = dict(n=len(smp), composition={f"{k[0]}|{k[1]}": v for k, v in sorted(comp.items())}, refusal_source=dict(src),
                 intent_label_match=sum(it[i]["judge_labels"]["match"] for i in T_ids), T_len=dict(p50=lens[len(lens) // 2], max=lens[-1], cutoff=cut),
                 variants=dict(sorted(Counter(C[i][0]["variant"] for i in T_ids).items())), T_policy=dict(Counter(C[i][0]["policy"] for i in T_ids)))
    print(json.dumps(stats))
    print("checks:", json.dumps(ck))
    if a.limit is None:
        json.dump(dict(stats=stats, checks=ck), open(CFG["paths"]["metrics"] / "s12_cov_validate.json", "w"), indent=1)
    print("S12_COV_ALL_PASS" if all(ck.values()) else "S12_COV_SOME_FAIL")


if __name__ == "__main__":
    main()
