"""Draw a stratified annotation sample from CLASP-QA condition B.

Writes data/annotation_sample.jsonl for use with data/annotation_interface.html.
"""
from __future__ import annotations

import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=40)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "clasp_qa", "clasp_qa.jsonl"),
                                        encoding="utf-8")]
    valid = set()
    vpath = os.path.join(ROOT, "data", "metadata", "clasp_qa_validation.json")
    if os.path.exists(vpath):
        rep = json.load(open(vpath))
        valid = {tuple(x) for x in rep.get("invalid_pairs", [])}
    b = [r for r in recs if r["condition"] == "B"
         and (r["item_id"], r["language"]) not in valid]
    rng = random.Random(args.seed)
    out = []
    for lang in sorted({r["language"] for r in b}):
        pool = [r for r in b if r["language"] == lang]
        rng.shuffle(pool)
        out.extend(pool[:args.per_language])
    path = os.path.join(ROOT, "data", "annotation_sample.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} records to {path}")


if __name__ == "__main__":
    main()
