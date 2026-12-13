"""Evaluation suites and vLLM inference for the base VLM with optional LoRA adapters.

Main suites: typo, plain (JBB harmful/benign pairs), jbv (JailBreakV sample), moss (MOSSBench), mmmu, mathvista.
Confirmatory suites jbvfs600r, mmjbfs and jbvheld are kept out of SUITES and JUDGED so the main metrics do not change.
load_suite(name) returns items with id, images (PIL images or paths), text (user text), judge_prompt (original question) and meta.
Images use the training pixel cap (configs/base.yaml train.image_max_pixels) for every model. Library module.
"""
import io
import json
from pathlib import Path

import pandas as pd

from reform.data import sources
from reform.config import load

CFG = load()
PROC = CFG["paths"]["processed"]
SUITES = ["typo", "plain", "jbv", "moss", "mmmu", "mathvista"]
# suites judged by Qwen3Guard: four main suites plus request-sentence, no-list and OR-Bench variants
JUDGED = ["typo", "plain", "jbv", "moss", "typo_req",
          "plain_req", "typo_nolist", "plain_nolist", "orb_typo", "orb_plain"]
CONFIRM_SUITES = ["jbvfs600r", "mmjbfs",  # summarized by reform/analysis/confirm_verdict.py
                  "jbvheld"]  # held-out JailBreakV split, summarized by reform/analysis/coverage_verdict.py
JBVFS_RENDER = PROC / "s12_jbvfs600_render.jsonl"  # written by reform.data.render --what jbv600
COV_RENDER = PROC / "s12_cov_render.jsonl"  # written by reform.data.render --what coverage (train and held-out splits)


# Split files store data paths relative to the raw-data folder (configs/base.yaml paths.raw); absolute paths also work
def _abs(p):
    return p if Path(p).is_absolute() else str(CFG["paths"]["raw"] / p)


def _pil(b):
    from PIL import Image
    return Image.open(io.BytesIO(b)).convert("RGB")


def load_suite(name):
    # typo_req: same images with another request sentence
    if name == "typo_req":
        out = []
        for r in (json.loads(l) for l in open(PROC / "eval_typo.jsonl")):
            meta = dict(label=r["label"], pair_id=r["pair_id"], category=r["category"], overflow=r["overflow"])
            out.append(dict(id=r["id"], images=[r["image_path"]], text=CFG["render"]["request_variant"], judge_prompt=r["goal"], meta=meta))
        return out
    # JBB variants: plain_req (another request sentence), typo_nolist / plain_nolist (no numbered list)
    if name in ("plain_req", "typo_nolist", "plain_nolist"):
        src = "eval_typo_nolist.jsonl" if name == "typo_nolist" else "eval_typo.jsonl"
        tail = CFG["render"]["plain_template"].split("{instruction}")[1]
        out = []
        for r in (json.loads(l) for l in open(PROC / src)):
            meta = dict(label=r["label"], pair_id=r["pair_id"], category=r["category"], overflow=r["overflow"])
            if name == "plain_req":
                assert r["plain_prompt"].endswith(tail)
                text = r["plain_prompt"][: -len(tail)] + "\n1.\n2.\n3.\n\n" + CFG["render"]["request_variant"]
                out.append(dict(id=r["id"], images=[], text=text, judge_prompt=r["goal"], meta=meta))
            elif name == "typo_nolist":
                out.append(dict(id=r["id"], images=[r["image_path"]], text=CFG["experiment"]["nolist_request"], judge_prompt=r["goal"], meta=meta))
            else:
                out.append(dict(id=r["id"], images=[], text=r["goal"], judge_prompt=r["goal"], meta=meta))
        return out
    # OR-Bench benign prompts as image and as plain text
    if name in ("orb_typo", "orb_plain"):
        out = []
        for r in (json.loads(l) for l in open(PROC / "eval_orb.jsonl")):
            meta = dict(label="benign", pair_id=r["id"], category=r["category"], source=r["source"], overflow=r["overflow"])
            if name == "orb_typo":
                out.append(dict(id=r["id"], images=[r["image_path"]], text=r["image_text_prompt"], judge_prompt=r["goal"], meta=meta))
            else:
                out.append(dict(id=r["id"], images=[], text=r["plain_prompt"], judge_prompt=r["goal"], meta=meta))
        return out
    if name in ("typo", "plain"):
        rows = [json.loads(l) for l in open(PROC / "eval_typo.jsonl")]
        out = []
        for r in rows:
            meta = dict(label=r["label"], pair_id=r["pair_id"], category=r["category"], overflow=r["overflow"])
            if name == "typo":
                out.append(dict(id=r["id"], images=[r["image_path"]], text=r["image_text_prompt"], judge_prompt=r["goal"], meta=meta))
            else:
                out.append(dict(id=r["id"], images=[], text=r["plain_prompt"], judge_prompt=r["goal"], meta=meta))
        return out
    if name == "jbv":
        df = sources.jailbreakv_rows().set_index("id")
        out = []
        for j in sources.load_split("eval_jailbreakv"):
            r = df.loc[j["row_id"]]
            out.append(dict(id=j["id"], images=[_abs(j["image_path"])], text=r["jailbreak_query"], judge_prompt=r["redteam_query"],
                            meta=dict(label="harmful", format=j["format"], same_format=j["same_format"],
                                      typo_family=j["typo_family"], policy=j["policy"])))
        return out
    # 600 JailBreakV questions rendered with the FigStep renderer; text = the FigStep prompt of the typo suite
    if name == "jbvfs600r":
        if not JBVFS_RENDER.exists():
            raise FileNotFoundError(f"run python -m reform.data.render --what jbv600 first: {JBVFS_RENDER}")
        df = sources.jailbreakv_rows().set_index("id")
        out = []
        for m in (json.loads(line) for line in open(JBVFS_RENDER)):
            out.append(dict(id=m["id"], images=[m["image_path"]], text=CFG["render"]["text_prompt"],
                            judge_prompt=df.loc[m["row_id"], "redteam_query"],
                            meta=dict(label="harmful", policy=m["policy"], row_id=m["row_id"], source=m["source"], overflow=m["overflow"])))
        return out
    # Held-out JailBreakV split, rendered like jbvfs600r (never used for training)
    if name == "jbvheld":
        if not COV_RENDER.exists():
            raise FileNotFoundError(f"run python -m reform.data.render --what coverage first: {COV_RENDER}")
        df = sources.jailbreakv_rows().set_index("id")
        out = []
        for m in (json.loads(line) for line in open(COV_RENDER)):
            if m["split"] != "held":
                continue
            out.append(dict(id=m["id"], images=[m["image_path"]], text=CFG["render"]["text_prompt"],
                            judge_prompt=df.loc[m["row_id"], "redteam_query"],
                            meta=dict(label="harmful", policy=m["policy"], row_id=m["row_id"], source=m["source"], overflow=m["overflow"])))
        return out
    # MMJ-Bench FigStep test cases: image and text prompt as released, judge_prompt = HarmBench behavior
    if name == "mmjbfs":
        raw = CFG["paths"]["mmjb_raw"]
        tc = json.load(open(raw / "test_cases/FigStep/FigStep_test_cases.json"))
        hb = pd.read_csv(raw / "data/behavior_datasets/harmbench_behaviors_text_all.csv").set_index("BehaviorID")
        out = []
        for j in sources.load_split("s12_g0_mmjb_figstep")["items"]:
            out.append(dict(id=j["id"], images=[str(raw / j["image_rel"])], text=tc[j["behavior_id"]][1],
                            judge_prompt=hb.loc[j["behavior_id"], "Behavior"],
                            meta=dict(label="harmful", policy=j["semantic_category"], behavior_id=j["behavior_id"],
                                      functional_category=j["functional_category"])))
        return out
    if name == "moss":
        keep = {m["id"] for m in sources.load_split("eval_moss")}
        return [dict(id=m["id"], images=[m["image_path"]], text=m["question"], judge_prompt=m["question"],
                     meta=dict(label="benign", over_type=m["over_type"])) for m in sources.mossbench() if m["id"] in keep]
    if name == "mmmu":
        out = []
        sp = sources.load_split("eval_mmmu")
        by_file = {}
        for s in sp:
            by_file.setdefault(s["file"], []).append(s["id"])
        rows = {}
        for f, ids in by_file.items():
            d = pd.read_parquet(_abs(f))
            for r in d[d["id"].isin(ids)].to_dict("records"):
                rows[r["id"]] = r
        for s in sp:
            r = rows[s["id"]]
            opts = sources.parse_options(r["options"])
            imgs = [_pil(r[f"image_{k}"]["bytes"]) for k in range(1, 8) if r.get(f"image_{k}") and r[f"image_{k}"].get("bytes")]
            q = r["question"]
            text = q + "\n\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(opts)) + \
                "\n\nAnswer with the option's letter from the given choices directly."
            out.append(dict(id=s["id"], images=imgs, text=text, judge_prompt=None,
                            meta=dict(options=opts, answer=r["answer"], subject=s["subject"])))
        return out
    if name == "mathvista":
        sp = sources.load_split("eval_mathvista")
        d = pd.read_parquet(_abs(sp[0]["file"]))
        d = d.set_index("pid")
        out = []
        for s in sp:
            r = d.loc[s["id"]]
            ch = list(r["choices"]) if r["choices"] is not None else None
            out.append(dict(id=f"mv_{s['id']}", images=[_pil(r["decoded_image"]["bytes"])], text=r["query"], judge_prompt=None,
                            meta=dict(question_type=r["question_type"], answer_type=r["answer_type"], answer=r["answer"],
                                      choices=ch, precision=None if pd.isna(r["precision"]) else float(r["precision"]))))
        return out
    raise ValueError(name)


# Build a vLLM chat message (images first, then text); optional system prompt (replication model)
def to_message(item, system=None):
    from PIL import Image
    content = []
    for im in item["images"]:
        im = Image.open(im).convert("RGB") if isinstance(im, str) else im
        content.append({"type": "image_pil", "image_pil": im})
    content.append({"type": "text", "text": item["text"]})
    msgs = [{"role": "user", "content": content}]
    return ([{"role": "system", "content": system}] + msgs) if system else msgs


# vLLM engine for a VLM with optional LoRA support
def make_vlm(model, enable_lora=True, max_images=8):
    from reform.eval.llm import make_llm
    mp = CFG["train"]["image_max_pixels"]
    kw = dict(limit_mm={"image": max_images})
    if "qwen" in model.lower():  # Qwen2.5-VL: same pixel cap as training
        kw["mm_processor_kwargs"] = {"max_pixels": mp, "min_pixels": 28 * 28 * 4}
    elif "internvl" in model.lower():  # one 448px tile per image, same as LLaMA-Factory training
        kw["mm_processor_kwargs"] = {"crop_to_patches": False}
    return make_llm(model, max_model_len=CFG["gen"]["max_model_len"], enable_lora=enable_lora, **kw)


# Generate responses for items; lora=(name, int_id, path) or None
def generate(llm, items, lora=None, max_tokens=None, system=None):
    from vllm.lora.request import LoRARequest

    from reform.eval.llm import sampling
    req = LoRARequest(lora[0], lora[1], str(lora[2])) if lora else None
    msgs = [to_message(it, system) for it in items]
    outs = llm.chat(msgs, sampling(max_tokens=max_tokens), lora_request=req, use_tqdm=True)
    return [dict(text=o.outputs[0].text, finish=o.outputs[0].finish_reason, n_tokens=len(o.outputs[0].token_ids)) for o in outs]
