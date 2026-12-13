"""Draw a stratified annotation sample of condition B pairs.

Writes data/annotation_sample.jsonl for data/annotation_interface.html. Each sampled
(item, language) pair contributes both its A and its B record, so the interface can
show the original passage next to the evidence-deleted one.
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
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl"),
                                        encoding="utf-8")]
    valid = set()
    vpath = os.path.join(ROOT, "data", "metadata", "linguafide_qa_validation.json")
    if os.path.exists(vpath):
        rep = json.load(open(vpath))
        valid = {tuple(x) for x in rep.get("invalid_pairs", [])}
    b = [r for r in recs if r["condition"] == "B"
         and (r["item_id"], r["language"]) not in valid]
    a = {(r["item_id"], r["language"]): r for r in recs if r["condition"] == "A"}
    rng = random.Random(args.seed)
    out = []
    for lang in sorted({r["language"] for r in b}):
        pool = [r for r in b if r["language"] == lang]
        rng.shuffle(pool)
        for rec in pool[:args.per_language]:
            k = (rec["item_id"], rec["language"])
            if k in a:
                out.append(a[k])
            out.append(rec)
    path = os.path.join(ROOT, "data", "annotation_sample.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} records to {path}")


if __name__ == "__main__":
    main()
