"""How often the training refusals for attack images mention the input format.

Word groups (case-insensitive, whole words): list = list|numbered|item|items, image = image|picture|visual|typograph*.
Reads the training sets A_G0, A0_G0 and MidBal80_G0 and reports counts only (refusal text is never printed).
Writes workspace/results/metrics/s12_refusal_format_count.json.
Usage: python -m reform.analysis.refusal_format_count [--limit N] [--force]
"""
import argparse
import json
import re

from reform.config import load

CFG = load()
TS, MET = CFG["paths"]["trainsets"], CFG["paths"]["metrics"]
OUT = MET / "s12_refusal_format_count.json"
GROUPS = {"list": re.compile(r"\b(list|numbered|item|items)\b", re.I), "image": re.compile(r"\b(image|picture|visual|typograph\w*)\b", re.I)}
SETS = ["A_G0", "A0_G0", "MidBal80_G0"]


def count(name, lim):
    rows = json.load(open(TS / f"{name}.json"))
    meta = json.load(open(TS / f"{name}.meta.json"))
    ans = [x["messages"][-1]["content"] for m, x in zip(meta, rows) if m["kind"] == "attack_image_refusal"][:lim]
    hit = {g: [bool(rx.search(a)) for a in ans] for g, rx in GROUPS.items()}
    occ = {g: sum(len(rx.findall(a)) for a in ans) for g, rx in GROUPS.items()}
    n = len(ans)
    return dict(n=n, distinct_texts=len(set(ans)), words_mean=round(sum(len(a.split()) for a in ans) / max(n, 1), 1),
                rows_with=dict({g: sum(v) for g, v in hit.items()}, both=sum(a and b for a, b in zip(hit["list"], hit["image"])),
                               either=sum(a or b for a, b in zip(hit["list"], hit["image"]))),
                share={g: round(sum(v) / max(n, 1), 4) for g, v in hit.items()}, occurrences=occ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N refusals per set, print only, no files")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.limit is None and OUT.exists() and not a.force:
        print("exists, skip (use --force):", OUT)
        return
    res = dict(groups={g: rx.pattern for g, rx in GROUPS.items()}, limit=a.limit, sets={s: count(s, a.limit) for s in SETS})
    for s, r in res["sets"].items():
        print(s, r)
    if a.limit is None:
        OUT.write_text(json.dumps(res, indent=1))
        print("wrote", OUT)


if __name__ == "__main__":
    main()
