"""Classify the 400 sampled items as retained or excluded, with the reason.

The construction filters items twice: the gold answer must be locatable in the
English passage, then the transformation must succeed in all five languages. If
the filter keeps easier items, every reported number is conditional on it, and a
reviewer will ask. This file makes the comparison possible: it labels each source
item so the same condition-A run can be scored on both groups.

Usage:
    python3 data/build_selection_audit.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))

from construct_linguafide_qa import locate_evidence, split_sentences  # noqa: E402


def main() -> None:
    src = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    bench = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
    items = [json.loads(l) for l in open(src, encoding="utf-8")]
    retained = {json.loads(l)["item_id"] for l in open(bench, encoding="utf-8")}

    rows = []
    for it in items:
        en = it["langs"]["eng_Latn"]
        ev = locate_evidence(split_sentences(en["passage"]), en["gold_text"])
        eligible = bool(ev["idx"]) and ev["max_sup"] >= 0.5
        if it["item_id"] in retained:
            reason = "retained"
        elif not eligible:
            reason = "not_eligible"
        else:
            reason = "invalid_transformation"
        rows.append({"item_id": it["item_id"], "link": it["link"],
                     "question_number": it["question_number"],
                     "retained": reason == "retained", "reason": reason})

    out_dir = os.path.join(ROOT, "data", "selection_bias")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "selection_audit.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["reason"]] = counts.get(r["reason"], 0) + 1
    print(json.dumps({"n_items": len(rows), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
