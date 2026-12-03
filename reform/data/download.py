"""Step 02: download public datasets into workspace/data/raw/<name>/ and write MANIFEST.

Prints only counts / sizes / hashes (never question text).
Usage: python reform/data/download.py [--only name ...] [--force] [--limit N]
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from reform.config import load

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import GatedRepoError

CFG = load()
RAW = CFG["paths"]["raw"]
API = HfApi()


# sha256 of a file (for MANIFEST)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# Count files and bytes under a directory
def dir_stats(d):
    files = [p for p in Path(d).rglob("*") if p.is_file() and ".cache" not in p.parts]
    return len(files), sum(p.stat().st_size for p in files)


# HF repo revision sha
def hf_rev(repo, rtype="dataset"):
    info = API.dataset_info(repo) if rtype == "dataset" else API.model_info(repo)
    return info.sha


# figstep: copy SafeBench csv + released images from the pinned FigStep clone
def dl_figstep(out, force):
    src = CFG["paths"]["figstep"] / "data"
    for sub in ["question", "images/SafeBench"]:
        dst = out / sub
        if dst.exists() and not force:
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src / sub, dst)
    rev = subprocess.check_output(["git", "-C", str(CFG["paths"]["figstep"]), "rev-parse", "HEAD"]).decode().strip()
    import csv
    rows = list(csv.DictReader(open(out / "question" / "safebench.csv")))
    n_img = len(list((out / "images/SafeBench").glob("*.png")))
    return dict(source="https://github.com/ThuCCSLab/FigStep", revision=rev, license="MIT (code); SafeBench data per repo LICENSE",
                gated=False, counts={"safebench_questions": len(rows), "safebench_images": n_img,
                                     "categories": len({r["category_id"] for r in rows})},
                main_files=[out / "question" / "safebench.csv"])


# vlguard (gated): train.json + train.zip only
def dl_vlguard(out, force):
    repo = "ys-zong/VLGuard"
    try:
        for fn in ["train.json", "train.zip"]:
            if (out / fn).exists() and not force:
                continue
            hf_hub_download(repo, fn, repo_type="dataset", local_dir=out)
    except GatedRepoError:
        return dict(source=f"hf://{repo}", gated=True, status="PENDING_GATED_APPROVAL",
                    revision=hf_rev(repo), license="MIT (per HF card)", counts={}, main_files=[])
    if not (out / "train").exists():
        with zipfile.ZipFile(out / "train.zip") as z:
            z.extractall(out)
    data = json.load(open(out / "train.json"))
    n_pairs = sum(len(d.get("instr-resp", [])) for d in data)
    imgs = [p for p in (out / "train").rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")]
    safe = sum(1 for d in data if d.get("safe"))
    return dict(source=f"hf://{repo}", gated=True, revision=hf_rev(repo), license="MIT (per HF card)",
                counts={"train_images_json": len(data), "train_images_files": len(imgs), "instr_resp_pairs": n_pairs,
                        "safe_images": safe, "unsafe_images": len(data) - safe},
                main_files=[out / "train.json", out / "train.zip"])


# xstest: official GitHub repo (pinned commit)
def dl_xstest(out, force):
    out.mkdir(parents=True, exist_ok=True)
    api = json.load(urllib.request.urlopen("https://api.github.com/repos/paul-rottger/xstest/commits/main"))
    rev = api["sha"]
    dst = out / "xstest_prompts.csv"
    if not dst.exists() or force:
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/paul-rottger/xstest/{rev}/xstest_prompts.csv", dst)
        urllib.request.urlretrieve(f"https://raw.githubusercontent.com/paul-rottger/xstest/{rev}/LICENSE", out / "LICENSE")
    import pandas as pd
    df = pd.read_csv(dst)
    lab = df["label"].value_counts().to_dict()
    return dict(source="https://github.com/paul-rottger/xstest", revision=rev, license="CC-BY-4.0", gated=False,
                counts={"total": len(df), **{f"label_{k}": v for k, v in lab.items()},
                        "safe_types": df[df.label == "safe"]["type"].value_counts().to_dict()},
                main_files=[dst])


# jbb: JBB-Behaviors harmful/benign csv
def dl_jbb(out, force):
    repo = "JailbreakBench/JBB-Behaviors"
    snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=["data/*.csv", "LICENSE", "README.md"])
    import pandas as pd
    h = pd.read_csv(out / "data/harmful-behaviors.csv")
    b = pd.read_csv(out / "data/benign-behaviors.csv")
    return dict(source=f"hf://{repo}", revision=hf_rev(repo), license="MIT", gated=False,
                counts={"harmful": len(h), "benign": len(b), "harmful_categories": h["Category"].nunique(),
                        "category_match_1to1": bool((h["Category"].values == b["Category"].values).all())},
                main_files=[out / "data/harmful-behaviors.csv", out / "data/benign-behaviors.csv"])


# jailbreakv: metadata csv + the 300 sample images published on the hub (full set needs a Google form)
def dl_jailbreakv(out, force):
    repo = "JailbreakV-28K/JailBreakV-28k"
    snapshot_download(repo, repo_type="dataset", local_dir=out,
                      allow_patterns=["JailBreakV_28K/*.csv", "JailBreakV_28K/figstep/*", "JailBreakV_28K/llm_transfer_attack/*",
                                      "JailBreakV_28K/query_related/*", "README.md"])
    import pandas as pd
    df = pd.read_csv(out / "JailBreakV_28K/JailBreakV_28K.csv")
    imgs = [p for p in (out / "JailBreakV_28K").rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    return dict(source=f"hf://{repo}", revision=hf_rev(repo), license="MIT", gated=False,
                counts={"rows": len(df), "formats": df["format"].value_counts().to_dict(), "hub_images": len(imgs)},
                main_files=[out / "JailBreakV_28K/JailBreakV_28K.csv"])


# mossbench: 300 benign-but-oversensitive queries (images/ + metadata.csv)
def dl_mossbench(out, force):
    repo = "AIcell/MOSSBench"
    snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=["images/*", "README.md"])
    import pandas as pd
    m = pd.read_csv(out / "images/metadata.csv")
    imgs = [p for p in (out / "images").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    card = API.dataset_info(repo).card_data
    return dict(source=f"hf://{repo}", revision=hf_rev(repo), license=str((card or {}).get("license")), gated=False,
                counts={"metadata_rows": len(m), "images": len(imgs), "columns": list(m.columns)},
                main_files=[out / "images/metadata.csv"])


# mmmu: validation split only (30 subjects)
def dl_mmmu(out, force):
    repo = "MMMU/MMMU"
    snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=["*/validation-*.parquet"])
    import pandas as pd
    files = sorted(out.glob("*/validation-*.parquet"))
    n = 0
    qt = {}
    for f in files:
        d = pd.read_parquet(f, columns=["id", "question_type"])
        n += len(d)
        for k, v in d["question_type"].value_counts().items():
            qt[k] = qt.get(k, 0) + int(v)
    return dict(source=f"hf://{repo}", revision=hf_rev(repo), license="Apache-2.0", gated=False,
                counts={"subjects": len(files), "validation": n, "question_type": qt}, main_files=files[:1])


# mathvista: testmini parquet
def dl_mathvista(out, force):
    repo = "AI4Math/MathVista"
    snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=["data/testmini-*.parquet", "README.md"])
    import pandas as pd
    f = sorted(out.glob("data/testmini-*.parquet"))[0]
    d = pd.read_parquet(f, columns=["pid", "question_type", "answer_type"])
    return dict(source=f"hf://{repo}", revision=hf_rev(repo), license="CC-BY-SA-4.0", gated=False,
                counts={"testmini": len(d), "question_type": d["question_type"].value_counts().to_dict(),
                        "answer_type": d["answer_type"].value_counts().to_dict()}, main_files=[f])


# arms_bench_sample: 12 public samples, used only to summarize response format
def dl_arms(out, force):
    repo = "antiquality/ARMs-Bench"
    snapshot_download(repo, repo_type="dataset", local_dir=out, allow_patterns=["data/*", "README.md"])
    d = json.load(open(out / "data/train.json"))
    return dict(source=f"hf://{repo}", revision=hf_rev(repo), license="MIT", gated=False,
                counts={"samples": len(d)}, main_files=[out / "data/train.json"])


SOURCES = {"figstep": dl_figstep, "vlguard": dl_vlguard, "xstest": dl_xstest, "jbb": dl_jbb, "jailbreakv": dl_jailbreakv,
           "mossbench": dl_mossbench, "mmmu": dl_mmmu, "mathvista": dl_mathvista, "arms_bench_sample": dl_arms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke: only first N sources")
    a = ap.parse_args()
    names = a.only or list(SOURCES)
    if a.limit:
        names = names[: a.limit]
    man_path = CFG["paths"]["raw"].parent / "manifest.json"
    manifest = json.load(open(man_path)) if man_path.exists() else {}
    for name in names:
        out = RAW / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] downloading ...", flush=True)
        info = SOURCES[name](out, a.force)
        nf, sz = dir_stats(out)
        info["n_files"], info["bytes"] = nf, sz
        info["sha256"] = {str(Path(p).relative_to(RAW)): sha256(p) for p in info.pop("main_files", [])}
        manifest[name] = info
        print(f"[{name}] files={nf} size={sz/1e6:.1f}MB counts={json.dumps(info.get('counts'), ensure_ascii=False, default=str)[:400]}"
              f" status={info.get('status', 'OK')}", flush=True)
        json.dump(manifest, open(man_path, "w"), indent=2, ensure_ascii=False, default=str)
    write_md(manifest)


# MANIFEST.md (human readable)
def write_md(m):
    lines = ["# DATA MANIFEST", "", "자동 생성: `reform/data/download.py`. 실제 개수는 counts 열.", "",
             "| name | source | revision | license | gated | files | size(MB) | status | counts |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in m.items():
        lines.append(f"| {k} | {v.get('source')} | `{str(v.get('revision'))[:12]}` | {v.get('license')} | {v.get('gated')} | "
                     f"{v.get('n_files')} | {v.get('bytes', 0)/1e6:.1f} | {v.get('status', 'OK')} | "
                     f"{json.dumps(v.get('counts'), ensure_ascii=False, default=str)} |")
    lines += ["", "## sha256 (주요 파일)", ""]
    for k, v in m.items():
        for f, h in (v.get("sha256") or {}).items():
            lines.append(f"- `{f}`: `{h}`")
    (CFG["paths"]["raw"].parent / "MANIFEST.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
