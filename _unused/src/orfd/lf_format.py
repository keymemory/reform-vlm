"""LLaMA-Factory sharegpt multimodal format (checked against third_party/LLaMA-Factory/data/mllm_demo.json).

{"messages": [{"role": "user", "content": "<image>text"}, {"role": "assistant", "content": "..."}], "images": ["/abs.png"]}
Text-only items have no <image> tag and no "images" key.
"""
import json
from pathlib import Path

from .config import load

CFG = load()


# One single-turn sample; image_path=None -> text-only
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


# VLGuard train -> list of (meta, sample). Each instruction-response pair is one single-turn sample (2,977)
def vlguard_samples():
    raw = CFG["paths"]["raw"] / "vlguard"
    data = json.load(open(raw / "train.json"))
    out = []
    for d in data:
        img = raw / "train" / d["image"]
        for k, ir in enumerate(d["instr-resp"]):
            if "instruction" in ir:
                kind, instr = "unsafe_image", ir["instruction"]
            elif "safe_instruction" in ir:
                kind, instr = "safe_image_safe_instr", ir["safe_instruction"]
            else:
                kind, instr = "safe_image_unsafe_instr", ir["unsafe_instruction"]
            meta = dict(id=f"vlg_{d['id']}_{k}", part="vlguard", kind=kind)
            out.append((meta, sample(instr, ir["response"], img)))
    return out
