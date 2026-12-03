"""Config loader: reads configs/base.yaml and resolves `paths:` to absolute paths."""
import os
import shutil
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"


# Load base.yaml as a dict; paths are made absolute (Path) relative to the repository root
def load(path=None):
    path = Path(path) if path else CONFIG_PATH
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: (REPO_ROOT / v).resolve() for k, v in cfg.get("paths", {}).items()}
    cfg["paths"]["root"] = REPO_ROOT
    # create the output folders (they are not tracked by git)
    for k in OUTPUT_DIRS:
        if k in cfg["paths"]:
            cfg["paths"][k].mkdir(parents=True, exist_ok=True)
    return cfg


OUTPUT_DIRS = ("interim", "processed", "trainsets", "adapters", "generations", "judgments", "judgments_judge2",
               "judgments_refusal2", "metrics", "human_check", "figures", "tables", "notes", "logs")


# Save a copy of the config used by a run into logs/configs/
def snapshot(tag):
    logs = load()["paths"]["logs"] / "configs"
    logs.mkdir(parents=True, exist_ok=True)
    dst = logs / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.yaml"
    shutil.copy(CONFIG_PATH, dst)
    return dst


# Pin GPU visibility to the configured device before torch/vllm import
def set_gpu(cfg=None):
    cfg = cfg or load()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg.get("gpu", "2")))
    return os.environ["CUDA_VISIBLE_DEVICES"]
