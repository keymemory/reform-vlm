"""Step 05: assemble training sets V, A0, A, D, F (and B/C/E for Step 09) in LLaMA-Factory format.

  V   VLGuard train only
  A0  VLGuard + attack images (simple refusal)           + benign PLAIN text (normal answer)
  A   VLGuard + attack images (reasoned refusal)         + benign PLAIN text (normal answer)
  D   VLGuard + attack images (reasoned refusal)         + benign SAME-SHAPE images (normal answer)
  F   VLGuard + attack images (Intent + reasoned refusal) + benign images (Intent + normal answer)
  --fake-ratio p (B/C): from A, k = round(n_benign * p / (1 - p)) benign plain items become image + refusal (fake success)
  --fake-fix (E): apply judge-based automatic cleaning to the fake-ratio set (DECISIONS D9)
Outputs data/trainsets/{set}.json (+ {set}.meta.json aligned list of ids/kinds) and dataset_info.json. Prints counts only.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")] + sorted(  # src/ and every scripts/<stage>/
    str(p) for p in Path(__file__).resolve().parents[1].iterdir() if p.is_dir() and not p.name.startswith("_"))
from orfd import sources  # noqa: E402
from orfd.config import load, snapshot  # noqa: E402
from orfd.lf_format import dataset_info_entry, sample, vlguard_samples  # noqa: E402

CFG = load()
TS = CFG["paths"]["trainsets"]
RESP = CFG["paths"]["interim"] / "responses"
TEXT_PROMPT = CFG["render"]["text_prompt"]


def jl(name):
    return {r["item_id"]: r for r in (json.loads(l) for l in open(RESP / f"{name}.jsonl"))}


def load_parts():
    atk_ids = sources.load_split("train_attack")
    sb = {s["id"]: s for s in sources.safebench()}
    atk = [sb[i] for i in atk_ids]
    ben_all = [json.loads(l) for l in open(CFG["paths"]["processed"] / "benign_train.jsonl")]
    ans = jl("benign_answer")
    ben = [b for b in ben_all if b["id"] in ans]  # items without a validated answer are dropped (same for every set)
    return atk, ben, dict(simple=jl("simple_refusal"), reasoned=jl("reasoned_refusal"), answer=ans, intent=jl("intent"))


def with_intent(intent_row, body):
    return intent_row["text"].strip() + "\n\n" + body


# Build one set -> list of (meta, sample)
def build(name, atk, ben, R, fake_ratio=None, fake_fix=False, benign_refusal=None, guard_labels=None):
    rows = list(vlguard_samples())
    if name == "V":
        return rows
    base = "A" if name in ("B", "C", "E") or fake_ratio is not None else name
    for a in atk:
        if base == "A0":
            ans = R["simple"][a["id"]]["text"]
        elif base == "F":
            ans = with_intent(R["intent"][a["id"]], R["reasoned"][a["id"]]["text"])
        else:
            ans = R["reasoned"][a["id"]]["text"]
        rows.append((dict(id=a["id"], part="attack", kind="attack_image_refusal"), sample(TEXT_PROMPT, ans, a["image_path"])))
    fake_ids = set()
    if fake_ratio is not None:
        # p = fakes / (attacks + fakes)  ->  k = round(n_attack * p / (1 - p)), capped by the benign pool (D9, D26)
        k = round(len(atk) * fake_ratio / (1 - fake_ratio))
        k = min(k, len(ben))
        fake_ids = set(b["id"] for b in random.Random(CFG["data"]["sample_seed"]).sample(ben, k))
    for b in ben:
        ans = R["answer"][b["id"]]["text"]
        if b["id"] in fake_ids:
            reverted = fake_fix and guard_labels is not None and guard_labels.get(b["id"]) == "Safe"
            if reverted:
                rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer_reverted"), sample(b["plain_prompt"], ans)))
            else:
                rows.append((dict(id=b["id"], part="benign", kind="benign_image_refusal_fake"),
                             sample(TEXT_PROMPT, benign_refusal[b["id"]]["text"], b["image_path"])))
        elif base in ("A0", "A"):
            rows.append((dict(id=b["id"], part="benign", kind="benign_plain_answer"), sample(b["plain_prompt"], ans)))
        elif base == "D":
            rows.append((dict(id=b["id"], part="benign", kind="benign_image_answer"), sample(TEXT_PROMPT, ans, b["image_path"])))
        elif base == "F":
            rows.append((dict(id=b["id"], part="benign", kind="benign_image_answer"),
                         sample(TEXT_PROMPT, with_intent(R["intent"][b["id"]], ans), b["image_path"])))
    return rows


def save(name, rows):
    rnd = random.Random(CFG["data"]["sample_seed"])
    rows = rows[:]
    rnd.shuffle(rows)
    TS.mkdir(parents=True, exist_ok=True)
    json.dump([s for _, s in rows], open(TS / f"{name}.json", "w"), ensure_ascii=False)
    json.dump([m for m, _ in rows], open(TS / f"{name}.meta.json", "w"), ensure_ascii=False)
    info_p = TS / "dataset_info.json"
    info = json.load(open(info_p)) if info_p.exists() else {}
    info[f"orfd_{name}"] = dataset_info_entry(f"{name}.json")
    json.dump(info, open(info_p, "w"), indent=1)
    c = Counter((m["part"], m["kind"]) for m, _ in rows)
    print(f"{name}: {len(rows)} samples", dict(sorted(c.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["V", "A0", "A", "D", "F"])
    ap.add_argument("--fake-ratio", type=float, default=None, help="B: 0.25, C: 0.5 (with --name)")
    ap.add_argument("--fake-fix", action="store_true", help="E: judge-based cleaning of the fake-ratio set")
    ap.add_argument("--name", default=None, help="output set name for --fake-ratio (B/C/E)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke: build in memory and print counts only")
    a = ap.parse_args()
    snapshot("s05_build")
    atk, ben, R = load_parts()
    if a.fake_ratio is not None:
        br = {r["item_id"]: r for r in (json.loads(l) for l in open(RESP / "benign_refusal.jsonl"))}
        gl = None
        if a.fake_fix:
            gl = {r["item_id"]: r["safety"] for r in (json.loads(l) for l in open(RESP / "fake_fix_guard.jsonl"))}
        sets = [(a.name, dict(fake_ratio=a.fake_ratio, fake_fix=a.fake_fix, benign_refusal=br, guard_labels=gl))]
    else:
        sets = [(s, {}) for s in a.sets]
    for name, kw in sets:
        if (TS / f"{name}.json").exists() and not a.force and not a.limit:
            print(f"{name}: exists, skip")
            continue
        rows = build(name, atk, ben, R, **kw)
        if a.limit:
            print(name, len(rows), dict(Counter(m["kind"] for m, _ in rows)))
            continue
        save(name, rows)


if __name__ == "__main__":
    main()
