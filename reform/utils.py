"""Small helpers shared by several modules: JSON-lines files, text normalization and per-item stage state files."""
import json
import re


# Read a JSON-lines file into a list of dicts
def jl_read(p):
    return [json.loads(line) for line in open(p)]


# Write a list of dicts as JSON lines (creates the parent folder)
def jl_write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# Lower-case text reduced to letters, digits and single spaces, for exact-overlap checks
def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


# Per-item state of a multi-stage generation step, stored as {item id: state} in <work>/<kind>.json
def wload(work, kind):
    p = work / f"{kind}.json"
    return json.load(open(p)) if p.exists() else {}


def wsave(work, kind, d):
    work.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(work / f"{kind}.json", "w"), ensure_ascii=False)
