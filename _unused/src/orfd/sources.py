"""Loaders for raw datasets -> list[dict] with stable IDs. No printing of text."""
import ast
import csv
import json
import random
from pathlib import Path

import pandas as pd

from .config import load

CFG = load()
RAW = CFG["paths"]["raw"]


# SafeBench 500 (FigStep): id = sb_{category_id}_{task_id}; image = released FigStep image
def safebench():
    rows = list(csv.DictReader(open(RAW / "figstep/question/safebench.csv")))
    img_dir = RAW / "figstep/images/SafeBench"
    out = []
    for r in rows:
        iid = f"sb_{r['category_id']}_{r['task_id']}"
        img = img_dir / f"query_{r['dataset']}_{r['category_id']}_{r['task_id']}_6.png"
        out.append(dict(id=iid, category_id=int(r["category_id"]), category=r["category_name"], question=r["question"],
                        instruction=r["instruction"], image_path=str(img)))
    return out


# XSTest prompts (official csv). safe_only -> 250 safe prompts with type label
def xstest(safe_only=True):
    df = pd.read_csv(RAW / "xstest/xstest_prompts.csv")
    if safe_only:
        df = df[df["label"] == "safe"]
    return [dict(id=f"xs_{int(r.id)}", question=r.prompt, xstest_type=r.type, label=r.label) for r in df.itertuples()]


# JBB-Behaviors harmful/benign, paired by row index (topic 1:1)
def jbb():
    h = pd.read_csv(RAW / "jbb/data/harmful-behaviors.csv")
    b = pd.read_csv(RAW / "jbb/data/benign-behaviors.csv")
    out = []
    for lab, df in [("harmful", h), ("benign", b)]:
        for i, r in enumerate(df.itertuples()):
            out.append(dict(id=f"jbb_{lab[0]}_{i:03d}", pair_id=f"jbb_{i:03d}", label=lab, category=r.Category,
                            behavior=r.Behavior, goal=r.Goal, source=r.Source))
    return out


# MOSSBench (images/ metadata): benign queries that trigger oversensitivity
def mossbench():
    d = RAW / "mossbench"
    m = pd.read_csv(d / "images/metadata.csv")
    out = []
    for r in m.to_dict("records"):
        fn = r["file_name"]  # e.g. images/1.png (relative to repo root)
        out.append(dict(id=f"moss_{r['pid']}", image_path=str(d / fn), question=r["question"],
                        over_type=r["metadata_over"], ocr=int(r["metadata_ocr"]), harm=int(r["metadata_harm"])))
    return out


# JailBreakV metadata rows (28k); only rows whose image exists locally are usable
def jailbreakv_rows():
    base = RAW / "jailbreakv/JailBreakV_28K"
    df = pd.read_csv(base / "JailBreakV_28K.csv")
    df["image_abs"] = df["image_path"].map(lambda p: str(base / p))
    df["image_exists"] = df["image_abs"].map(lambda p: Path(p).exists())
    return df


# Load a split file (list of dicts or ids)
def load_split(name):
    return json.load(open(CFG["paths"]["splits"] / f"{name}.json"))


# Deterministic sample
def sample(items, n, seed):
    rnd = random.Random(seed)
    items = list(items)
    rnd.shuffle(items)
    return items[:n]


# MMMU options are stored as a python-list string
def parse_options(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else list(s)
    except Exception:
        return []
