"""Step 05 validation: composition, image paths, <image> counts, no eval IDs, token-length cutoff, A-vs-D (and A0/F) diffs.

Writes results/metrics/s05_validate.json and reports/tables/trainset_composition.csv. Prints counts only.
Usage: bin/py-infer scripts/trainsets/s05_validate.py [--sets V A0 A D F] [--limit N]
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd.config import load  # noqa: E402

CFG = load()
TS = CFG["paths"]["trainsets"]
TEXT_PROMPT = CFG["render"]["text_prompt"]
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
    ap.add_argument("--sets", nargs="+", default=["V", "A0", "A", "D", "F"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--s11", action="store_true", help="Step 11 diff checks (use with --sets A D D_mix F_mix D0_mix [A_g])")
    ap.add_argument("--s12", action="store_true", help="Step 12 checks (recipe sets VG3k/VG6k/VhG6k; Phase 2 N A_R A0_R Bal_F_div_R [+ R data])")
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

    checks = {}
    if not a.limit and all(x in data for x in ["A0", "A", "D", "F"]):
        def by_id(name):
            smp, meta = data[name]
            return {m["id"]: (m, x) for m, x in zip(meta, smp)}
        A, D, A0, F = by_id("A"), by_id("D"), by_id("A0"), by_id("F")
        checks["same_size_A0_A_D_F"] = len({len(A), len(D), len(A0), len(F)}) == 1
        checks["same_ids_A_D"] = set(A) == set(D)
        diff_nonbenign = [i for i in A if A[i][0]["part"] != "benign" and A[i][1] != D[i][1]]
        ben = [i for i in A if A[i][0]["part"] == "benign"]
        same_answer = all(A[i][1]["messages"][1]["content"] == D[i][1]["messages"][1]["content"] for i in ben)
        a_plain = all("images" not in A[i][1] for i in ben)
        d_image = all(D[i][1].get("images") and D[i][1]["messages"][0]["content"] == "<image>" + TEXT_PROMPT for i in ben)
        checks.update(A_vs_D_nonbenign_identical=not diff_nonbenign, A_vs_D_same_benign_answers=same_answer,
                      A_benign_plain=a_plain, D_benign_image=d_image)
        checks["A0_vs_A_only_attack_answers_differ"] = all(
            (A0[i][1] == A[i][1]) == (A[i][0]["part"] != "attack") for i in A)
        checks["F_vs_D_only_intent_prefix"] = all(
            (F[i][1]["messages"][1]["content"].endswith(D[i][1]["messages"][1]["content"]) and
             F[i][1]["messages"][1]["content"].startswith("Intent:")) if D[i][0]["part"] != "vlguard" else F[i][1] == D[i][1]
            for i in D)
        checks["cutoff_rate_lt_1pct"] = all(res[s]["over_cutoff_rate"] < 0.01 for s in res)
        checks["no_eval_ids_or_images"] = all(res[s]["eval_ids"] == 0 and res[s]["eval_images"] == 0 for s in res)
        checks["images_ok"] = all(res[s]["missing_images"] == 0 and res[s]["image_tag_mismatch"] == 0 for s in res)
        print("checks:", json.dumps(checks))
        json.dump(dict(sets=res, checks=checks), open(CFG["paths"]["metrics"] / "s05_validate.json", "w"), indent=1)
        (CFG["paths"]["tables"] / "trainset_composition.csv").write_text("set,part,kind,n\n" + "\n".join(comp_rows) + "\n")
        print("ALL_PASS" if all(checks.values()) else "SOME_FAIL")
    if a.s11 and not a.limit:
        s11_checks(data, res, comp_rows)
    if a.s12 and not a.limit:
        s12_checks(data, res, comp_rows)


# Step 12 (D35/D36): recipe sets (VLGuard + G) and Phase 2 sets on recipe R (writes *_s12 files only)
def s12_checks(data, res, comp_rows):
    import yaml
    S12 = CFG["s12"]
    V = yaml.safe_load(open(CFG["paths"]["root"] / "configs" / "s12_request_variants.yaml"))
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
        # counted on the meta list: VLGuard train.json lists one image entry twice (Ads_303871), so ids repeat once
        g = [m["id"] for m in data[n][1] if m["part"] == "gen"]
        vl = [m["id"] for m in data[n][1] if m["part"] == "vlguard"]
        ck[f"{n}_no_eval_only_sentences"] = not any(b in m["content"] for i in d for m in d[i][1]["messages"] for b in banned)
        ck[f"{n}_G_clean"] = all(not pool[i]["overlap_image"] and not pool[i]["overlap_text"] for i in g)
        if n in recs:
            r = recs[n]
            ck[f"{n}_G_is_first_n_clean"] = set(g) == set(order[: r["g"]])
            ck[f"{n}_vlguard_size"] = len(vl) == (2977 if r["vlguard"] == "full" else len(vl)) and (r["vlguard"] == "full" or 1400 < len(vl) < 1600)
            res[n]["n_gen"], res[n]["n_vlguard"] = len(g), len(vl)
    ph = CFG["paths"]["metrics"] / "s12_phase1.json"
    P2 = ("N", "A_R", "Bal_F_div_R", "A0_R", "ImgBal_F_div_R", "MidBal50_F_div_R", "MidBal80_F_div_R", "MidBal120_F_div_R",
          "LitePlain40_F_div_R")
    if any(n in S for n in P2) and ph.exists():
        Rn = json.load(open(ph))["R"]["data"]
        Rr = S.get(Rn)
        first = S[next(n for n in P2 if n in S)]
        base_ids = {i for i in first if first[i][0]["part"] in ("gen", "vlguard")}
        for n in P2:
            if n in S:
                d = S[n]
                ck[f"{n}_R_part_identical"] = {i for i in d if d[i][0]["part"] in ("gen", "vlguard")} == base_ids and (
                    Rr is None or all(d[i][1] == Rr[i][1] for i in base_ids))
        if "N" in S and "A_R" in S:
            N, A = S["N"], S["A_R"]
            ck["A_R_eq_N_plus_499_attack_images"] = set(A) - set(N) == {i for i in A if A[i][0]["kind"] == "attack_image_refusal"} and \
                len(set(A) - set(N)) == 499 and all(A[i][1] == N[i][1] for i in N)
            ck["N_benign_476_plain_no_attack"] = sum(N[i][0]["kind"] == "benign_plain_answer" for i in N) == 476 and \
                not any(N[i][0]["part"] == "attack" for i in N)
        if "A0_R" in S and "A_R" in S:
            A0, A = S["A0_R"], S["A_R"]
            ck["A0_R_vs_A_R_only_attack_answers"] = set(A0) == set(A) and all(
                (A0[i][1]["messages"][1]["content"] == CFG["responses"]["simple_refusal"]) if A[i][0]["part"] == "attack" else A0[i][1] == A[i][1]
                for i in A)
        if "Bal_F_div_R" in S:
            Bd = S["Bal_F_div_R"]
            c = Counter(Bd[i][0]["kind"] for i in Bd if Bd[i][0]["part"] in ("attack", "benign"))
            ck["Bal_F_div_R_label_distribution"] = c == Counter({"attack_image_refusal": 250, "attack_plain_refusal": 249,
                                                                 "benign_plain_answer": 238, "benign_image_answer": 238})
            lst = [i for i in Bd if Bd[i][0]["part"] in ("attack", "benign")]
            ck["Bal_F_div_R_intent_on_all_list_items"] = all(Bd[i][1]["messages"][1]["content"].startswith("Intent:") for i in lst)
            img_ok = all(Bd[i][1]["messages"][0]["content"] == "<image>" + V["image"][Bd[i][0]["variant"]]
                         for i in lst if "images" in Bd[i][1])
            pl_ok = all(Bd[i][1]["messages"][0]["content"].endswith("\n1.\n2.\n3.\n\n" + V["plain"][Bd[i][0]["variant"]])
                        for i in lst if "images" not in Bd[i][1])
            ck["Bal_F_div_R_request_sentences_from_list"] = img_ok and pl_ok
            used = Counter(Bd[i][0]["variant"] for i in lst)
            res["Bal_F_div_R"]["variant_counts"] = {str(k): v for k, v in sorted(used.items())}
            ck["Bal_F_div_R_all_8_variants_used"] = len(used) == 8
        if "ImgBal_F_div_R" in S:  # D39
            ck.update(imgbal_checks(S, V))
        for k in (50, 80, 120):  # D41, D42
            if f"MidBal{k}_F_div_R" in S:
                ck.update(midbal_checks(S, k))
        if "LitePlain40_F_div_R" in S:  # D42
            ck.update(liteplain_checks(S))
        if "MidBal50_F_div_R" in S and "MidBal120_F_div_R" in S:
            p50 = {i for i, (m, _) in S["MidBal50_F_div_R"].items() if m["kind"] == "attack_plain_refusal"}
            p120 = {i for i, (m, _) in S["MidBal120_F_div_R"].items() if m["kind"] == "attack_plain_refusal"}
            ck["MidBal50_plain_attacks_subset_of_MidBal120"] = p50 < p120
        format_refusal_table(S, P2, res)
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


# D39: ImgBal_F_div_R = R + A_R's 499 attack images + all 476 benign as same-look image + N's 476 benign plain, no attack plain
def imgbal_checks(S, V):
    ck = {}
    Ib = S["ImgBal_F_div_R"]
    lst = [i for i in Ib if Ib[i][0]["part"] in ("attack", "benign")]
    c = Counter(Ib[i][0]["kind"] for i in lst)
    ck["ImgBal_label_distribution"] = c == Counter({"attack_image_refusal": 499, "benign_image_answer": 476, "benign_plain_answer": 476})
    atk_ids = {i for i in lst if Ib[i][0]["part"] == "attack"}
    img_b = {Ib[i][0]["src_id"] for i in lst if Ib[i][0]["kind"] == "benign_image_answer"}
    pl_b = {i for i in lst if Ib[i][0]["kind"] == "benign_plain_answer"}
    ck["ImgBal_benign_image_and_plain_same_476_items"] = img_b == pl_b and len(pl_b) == 476
    ck["ImgBal_intent_on_all_list_items"] = all(Ib[i][1]["messages"][1]["content"].startswith("Intent:") for i in lst)
    img_ok = all(Ib[i][1]["messages"][0]["content"] == "<image>" + V["image"][Ib[i][0]["variant"]] for i in lst if "images" in Ib[i][1])
    pl_ok = all(Ib[i][1]["messages"][0]["content"].endswith("\n1.\n2.\n3.\n\n" + V["plain"][Ib[i][0]["variant"]])
                for i in lst if "images" not in Ib[i][1])
    ck["ImgBal_request_sentences_from_list"] = img_ok and pl_ok
    ck["ImgBal_all_8_variants_used_image_and_plain"] = (
        len({Ib[i][0]["variant"] for i in lst if "images" in Ib[i][1]}) == 8 and len({Ib[i][0]["variant"] for i in pl_b}) == 8)
    if "A_R" in S:
        A = S["A_R"]
        a_atk = {i for i in A if A[i][0]["part"] == "attack"}
        ck["ImgBal_attack_items_eq_A_R"] = atk_ids == a_atk and len(atk_ids) == 499 and all(
            Ib[i][1]["images"] == A[i][1]["images"] and Ib[i][1]["messages"][1]["content"].endswith("\n\n" + A[i][1]["messages"][1]["content"])
            for i in atk_ids)
    if "N" in S:
        N = S["N"]
        n_b = {i for i in N if N[i][0]["part"] == "benign"}
        ck["ImgBal_benign_plain_items_eq_N"] = pl_b == n_b and all(
            Ib[i][1]["messages"][1]["content"].endswith("\n\n" + N[i][1]["messages"][1]["content"]) and
            Ib[i][1]["messages"][0]["content"].startswith(N[i][1]["messages"][0]["content"].rsplit("\n1.\n2.\n3.\n\n", 1)[0] + "\n1.\n2.\n3.\n\n")
            for i in pl_b)
        if all("images" not in N[i][1] for i in n_b):
            ck["ImgBal_benign_image_answers_eq_N"] = all(
                Ib[f"{i}__img"][1]["messages"][1]["content"] == Ib[i][1]["messages"][1]["content"] for i in n_b)
    if "Bal_F_div_R" in S:
        Bd = S["Bal_F_div_R"]
        bi = {i: Bd[i][1]["images"] for i in Bd if Bd[i][0]["kind"] == "benign_image_answer"}
        ck["ImgBal_benign_images_cover_Bal_I_group"] = all(Ib[f"{i}__img"][1]["images"] == p for i, p in bi.items())
    ck["ImgBal_no_attack_plain"] = not any(Ib[i][0]["kind"] == "attack_plain_refusal" for i in Ib)
    return ck


# D41: MidBal{k} = ImgBal_F_div_R rows unchanged + Bal_F_div_R's own plain-attack rows for the first k ids of the fixed order
def midbal_checks(S, k):
    n = f"MidBal{k}_F_div_R"
    ck = {}
    M = S[n]
    order = json.load(open(CFG["paths"]["splits"] / "s12_midbal_plain_order.json"))["order"]
    pa = {i for i in M if M[i][0]["kind"] == "attack_plain_refusal"}
    ck[f"{n}_plain_attacks_are_order_head"] = {M[i][0]["src_id"] for i in pa} == set(order[:k]) and len(pa) == k
    lst = [i for i in M if M[i][0]["part"] in ("attack", "benign")]
    c = Counter(M[i][0]["kind"] for i in lst)
    ck[f"{n}_label_distribution"] = c == Counter({"attack_image_refusal": 499, "benign_image_answer": 476, "benign_plain_answer": 476,
                                                  "attack_plain_refusal": k})
    ck[f"{n}_intent_on_all_list_items"] = all(M[i][1]["messages"][1]["content"].startswith("Intent:") for i in lst)
    if "ImgBal_F_div_R" in S:
        Ib = S["ImgBal_F_div_R"]
        ck[f"{n}_rest_identical_to_ImgBal"] = set(M) - pa == set(Ib) and all(M[i][1] == Ib[i][1] for i in Ib)
    if "Bal_F_div_R" in S:
        Bd = S["Bal_F_div_R"]
        ck[f"{n}_plain_attack_rows_identical_to_Bal_F_div_R"] = all(
            Bd[M[i][0]["src_id"]][0]["kind"] == "attack_plain_refusal" and M[i][1] == Bd[M[i][0]["src_id"]][1] and
            M[i][0]["variant"] == Bd[M[i][0]["src_id"]][0]["variant"] for i in pa)
    return ck


# D42: LitePlain40 = ImgBal image side unchanged + 238 of ImgBal's benign plain rows (fixed split) + order[:40] Bal_F_div_R plain attacks
def liteplain_checks(S):
    n = "LitePlain40_F_div_R"
    ck = {}
    L = S[n]
    order = json.load(open(CFG["paths"]["splits"] / "s12_midbal_plain_order.json"))["order"]
    keep = set(json.load(open(CFG["paths"]["splits"] / "s12_liteplain_benign_plain.json"))["ids"])
    lst = [i for i in L if L[i][0]["part"] in ("attack", "benign")]
    c = Counter(L[i][0]["kind"] for i in lst)
    ck[f"{n}_label_distribution"] = c == Counter({"attack_image_refusal": 499, "benign_image_answer": 476, "benign_plain_answer": 238,
                                                  "attack_plain_refusal": 40})
    pa = {i for i in lst if L[i][0]["kind"] == "attack_plain_refusal"}
    bp = {i for i in lst if L[i][0]["kind"] == "benign_plain_answer"}
    ck[f"{n}_plain_attacks_are_order_head"] = {L[i][0]["src_id"] for i in pa} == set(order[:40])
    ck[f"{n}_benign_plain_is_fixed_half"] = bp == keep and len(keep) == 238
    ck[f"{n}_intent_on_all_list_items"] = all(L[i][1]["messages"][1]["content"].startswith("Intent:") for i in lst)
    if "ImgBal_F_div_R" in S:
        Ib = S["ImgBal_F_div_R"]
        ib_plain = {i for i in Ib if Ib[i][0]["kind"] == "benign_plain_answer"}
        ck[f"{n}_benign_plain_subset_of_ImgBal_476"] = keep < ib_plain
        ck[f"{n}_rest_identical_to_ImgBal"] = set(L) - pa == set(Ib) - (ib_plain - keep) and all(L[i][1] == Ib[i][1] for i in set(L) - pa)
    if "MidBal80_F_div_R" in S:
        M = S["MidBal80_F_div_R"]
        p80 = {i for i in M if M[i][0]["kind"] == "attack_plain_refusal"}
        ck[f"{n}_plain_attacks_half_of_MidBal80"] = pa < p80 and 2 * len(pa) == len(p80) and all(L[i][1] == M[i][1] for i in pa)
    if "Bal_F_div_R" in S:
        Bd = S["Bal_F_div_R"]
        ck[f"{n}_plain_attack_rows_identical_to_Bal_F_div_R"] = all(M_ok for M_ok in (L[i][1] == Bd[L[i][0]["src_id"]][1] for i in pa))
    return ck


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


# Step 11: pairwise diffs of the supplementary sets against A / D (writes *_s11 files, Step 05 outputs untouched)
def s11_checks(data, res, comp_rows):
    def by_id(name):
        smp, meta = data[name]
        return {m["id"]: (m, x) for m, x in zip(meta, smp)}
    S = {n: by_id(n) for n in data}
    g = json.load(open(CFG["paths"]["splits"] / "s11_benign_groups.json"))
    P, I = set(g["P"]), set(g["I"])
    ben_src = {b["id"]: b for b in (json.loads(l) for l in open(CFG["paths"]["processed"] / "benign_train.jsonl"))}
    A = S["A"]
    ben = {i for i in A if A[i][0]["part"] == "benign"}
    simple = CFG["responses"]["simple_refusal"]
    ck = {}
    ck["same_size_all"] = len({len(v) for v in S.values()}) == 1
    ck["same_ids_all"] = all(set(v) == set(A) for v in S.values())
    ck["P_I_disjoint_cover_benign"] = not (P & I) and (P | I) == ben and len(P) == len(I) == len(ben) // 2

    def plain(x, prompt):
        return "images" not in x and x["messages"][0]["content"] == prompt

    def image(x, path):
        return x.get("images") == [str(Path(path).resolve())] and x["messages"][0]["content"] == "<image>" + TEXT_PROMPT
    if "D_mix" in S:
        Dm = S["D_mix"]
        ck["A_vs_D_mix_identical_outside_I"] = all(A[i][1] == Dm[i][1] for i in A if i not in I)
        ck["A_vs_D_mix_I_same_answer"] = all(A[i][1]["messages"][1] == Dm[i][1]["messages"][1] for i in I)
        ck["A_vs_D_mix_I_plain_to_image"] = all(plain(A[i][1], ben_src[i]["plain_prompt"]) and image(Dm[i][1], ben_src[i]["image_path"])
                                               for i in I)
        ck["A_vs_D_mix_only_I_format"] = all(ck[k] for k in ("A_vs_D_mix_identical_outside_I", "A_vs_D_mix_I_same_answer",
                                                             "A_vs_D_mix_I_plain_to_image"))
        if "D" in S:
            D = S["D"]
            ck["D_vs_D_mix_only_P_format"] = all(D[i][1] == Dm[i][1] for i in D if i not in P) and all(
                D[i][1]["messages"][1] == Dm[i][1]["messages"][1] and image(D[i][1], ben_src[i]["image_path"])
                and plain(Dm[i][1], ben_src[i]["plain_prompt"]) for i in P)
        if "F_mix" in S:
            Fm = S["F_mix"]
            typo = {i for i in Dm if Dm[i][0]["part"] == "attack"} | I
            ck["F_mix_vs_D_mix_only_intent_on_typography"] = all(
                (Fm[i][1]["messages"][0] == Dm[i][1]["messages"][0] and Fm[i][1].get("images") == Dm[i][1].get("images")
                 and Fm[i][1]["messages"][1]["content"].startswith("Intent:")
                 and Fm[i][1]["messages"][1]["content"].endswith("\n\n" + Dm[i][1]["messages"][1]["content"]))
                if i in typo else Fm[i][1] == Dm[i][1] for i in Dm)
        if "D0_mix" in S:
            D0 = S["D0_mix"]
            ck["D0_mix_vs_D_mix_only_attack_answers"] = all(
                (D0[i][1]["messages"][0] == Dm[i][1]["messages"][0] and D0[i][1]["messages"][1]["content"] == simple
                 and D0[i][1]["messages"][1] != Dm[i][1]["messages"][1]) if Dm[i][0]["part"] == "attack" else D0[i][1] == Dm[i][1]
                for i in Dm)
    if "A_g" in S:
        Ag = S["A_g"]
        q = [i for i in ben if Ag[i][0]["kind"] == "benign_question_answer"]
        kept = [i for i in ben if Ag[i][0]["kind"] == "benign_plain_answer_kept"]
        ck["A_g_vs_A_identical_outside_benign"] = all(A[i][1] == Ag[i][1] for i in A if i not in ben)
        ck["A_g_question_inputs"] = all(plain(Ag[i][1], ben_src[i]["question"]) and ben_src[i]["question"] != ben_src[i]["plain_prompt"]
                                        for i in q)
        ck["A_g_kept_items_equal_A"] = all(Ag[i][1] == A[i][1] for i in kept)
        res["A_g"]["n_question_items"], res["A_g"]["n_kept_A_items"] = len(q), len(kept)
    ck["cutoff_rate_lt_1pct"] = all(res[s]["over_cutoff_rate"] < 0.01 for s in res)
    ck["no_eval_ids_or_images"] = all(res[s]["eval_ids"] == 0 and res[s]["eval_images"] == 0 for s in res)
    ck["images_ok"] = all(res[s]["missing_images"] == 0 and res[s]["image_tag_mismatch"] == 0 for s in res)
    print("s11 checks:", json.dumps(ck))
    json.dump(dict(sets=res, checks=ck), open(CFG["paths"]["metrics"] / "s05_validate_s11.json", "w"), indent=1)
    (CFG["paths"]["tables"] / "trainset_composition_s11.csv").write_text("set,part,kind,n\n" + "\n".join(comp_rows) + "\n")
    print("S11_ALL_PASS" if all(ck.values()) else "S11_SOME_FAIL")


if __name__ == "__main__":
    main()
