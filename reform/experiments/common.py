"""Shared utilities for REFORM follow-up experiments (train YAML generation and quick dataset validation)."""
import json
from pathlib import Path

import yaml

from reform.config import load

CFG = load()
ROOT = CFG["paths"]["root"]
TRAIN_CFG_DIR = ROOT / "configs" / "train"
TEMPLATE_CFG = TRAIN_CFG_DIR / "MidBal80_G0_s42.yaml"
DEFAULT_SEEDS = (42, 43, 44)


def write_train_configs(set_names, seeds=DEFAULT_SEEDS, force=False):
    """Write LLaMA-Factory LoRA configs matching MidBal80_G0_s42.yaml hyperparams."""
    base = yaml.safe_load(open(TEMPLATE_CFG))
    written = []
    for name in set_names:
        for seed in seeds:
            run = f"{name}_s{seed}"
            dst = TRAIN_CFG_DIR / f"{run}.yaml"
            if dst.exists() and not force:
                continue
            cfg = dict(base)
            cfg["dataset"] = f"orfd_{name}"
            cfg["output_dir"] = f"../../outputs/adapters/{run}"
            cfg["seed"] = int(seed)
            with open(dst, "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            written.append(run)
    return written


def check_trainset(name):
    """Lightweight sanity check: file existence, <image> tag count, non-empty messages."""
    ts = CFG["paths"]["trainsets"]
    rows = json.load(open(ts / f"{name}.json"))
    meta = json.load(open(ts / f"{name}.meta.json"))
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
