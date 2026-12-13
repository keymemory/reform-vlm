"""Shared helpers for the Section 5.4 experiments: training commands for new sets and a quick training-set check."""
import json
from pathlib import Path

from reform.trainsets.build import TS

DEFAULT_SEEDS = (42,)  # the Section 5.4 runs use seed 42


# Print the LoRA training command of each run: configs/train.yaml with the per-run dataset, seed and output_dir.
# The command runs inside workspace/third_party/LLaMA-Factory, like the main runs.
def print_train_commands(set_names, seeds=DEFAULT_SEEDS):
    print("training commands (run inside workspace/third_party/LLaMA-Factory):")
    runs = []
    for name in set_names:
        for seed in seeds:
            run = f"{name}_s{seed}"
            print(f"llamafactory-cli train ../../../configs/train.yaml dataset=reform_{name} seed={seed} "
                  f"output_dir=../../outputs/adapters/{run}")
            runs.append(run)
    return runs


# Light check of a saved set: rows and meta of equal length, image files present, one <image> tag per image, no empty message
def check_trainset(name):
    rows = json.load(open(TS / f"{name}.json"))
    meta = json.load(open(TS / f"{name}.meta.json"))
    assert len(rows) == len(meta), f"{name}: rows/meta length mismatch"
    missing_img, tag_mismatch, empty_msg = 0, 0, 0
    for x in rows:
        imgs = x.get("images") or []
        for p in imgs:
            if not Path(p).exists():
                missing_img += 1
        n_tags = sum(m["content"].count("<image>") for m in x["messages"])
        if n_tags != len(imgs):
            tag_mismatch += 1
        if any(not m["content"].strip() for m in x["messages"]):
            empty_msg += 1
    ok = missing_img == 0 and tag_mismatch == 0 and empty_msg == 0
    res = dict(name=name, n=len(rows), missing_img=missing_img, tag_mismatch=tag_mismatch, empty_msg=empty_msg, ok=ok)
    print("validate", json.dumps(res))
    assert ok, f"{name} failed sanity check: {res}"
    return res
