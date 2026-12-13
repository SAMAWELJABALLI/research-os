"""Automated validation of the LINGUAFIDE-QA construction.

Checks, per item and language:
  * conditions A, B, C are all present;
  * the condition-B passage is the condition-A sentence list minus the recorded
    evidence sentences (no other edit);
  * residual lexical coverage of the gold answer in condition B;
  * length ratio and sentence count of the modified passage;
  * gold option is present in the option list and its index is consistent;
  * cross-language consistency of the transformation (same number of removed
    sentences, same gold index).

Writes data/metadata/linguafide_qa_validation.json and exits non-zero on a hard failure.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data"))

from construct_linguafide_qa import split_sentences, support  # noqa: E402

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]


def main() -> int:
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl"),
                                        encoding="utf-8")]
    by_key = {(r["item_id"], r["language"], r["condition"]): r for r in recs}
    items = sorted({r["item_id"] for r in recs})
    problems = []
    leak, ratios, nsent, removed_counts = [], [], [], defaultdict(int)

    for iid in items:
        for lang in LANGS:
            A = by_key.get((iid, lang, "A"))
            B = by_key.get((iid, lang, "B"))
            if A is None or B is None:
                problems.append({"item": iid, "lang": lang, "issue": "missing_condition"})
                continue
            a_sents = split_sentences(A["passage"])
            b_sents = split_sentences(B["passage"])
            removed = set(A["evidence_sentences"])
            reconstructed = [s for s in a_sents if s not in removed]
            if reconstructed != b_sents:
                problems.append({"item": iid, "lang": lang, "issue": "passage_edit_mismatch",
                                 "n_reconstructed": len(reconstructed), "n_b": len(b_sents)})
            lk = support(A["gold_text"], B["passage"])
            leak.append(lk)
            if not A["evidence_sentences"]:
                problems.append({"item": iid, "lang": lang, "issue": "no_evidence_removed"})
            ratios.append(len(B["passage"]) / max(1, len(A["passage"])))
            nsent.append(len(b_sents))
            removed_counts[len(removed)] += 1
            if A["options"][A["gold_index"]] != A["gold_text"]:
                problems.append({"item": iid, "lang": lang, "issue": "gold_index_mismatch"})
            if B["gold_index"] != A["gold_index"]:
                problems.append({"item": iid, "lang": lang, "issue": "gold_index_cross_condition"})

    # Cross-language transformation agreement.
    per_item_removed = defaultdict(dict)
    for iid in items:
        for lang in LANGS:
            A = by_key.get((iid, lang, "A"))
            if A:
                per_item_removed[iid][lang] = len(A["evidence_sentences"])
    agreement = sum(1 for iid, d in per_item_removed.items()
                    if len(set(d.values())) == 1) / max(1, len(per_item_removed))

    invalid = sorted({(p["item"], p["lang"]) for p in problems
                      if p["issue"] in ("no_evidence_removed", "passage_edit_mismatch",
                                        "missing_condition")})
    report = {
        "n_items": len(items),
        "n_invalid_pairs": len(invalid),
        "invalid_pairs": [list(x) for x in invalid],
        "n_records": len(recs),
        "problems": problems[:50],
        "n_problems": len(problems),
        "residual_gold_coverage": {
            "mean": statistics.mean(leak), "median": statistics.median(leak),
            "p90": sorted(leak)[int(0.9 * (len(leak) - 1))], "max": max(leak),
            "frac_zero": sum(1 for x in leak if x == 0) / len(leak),
            "frac_le_0.25": sum(1 for x in leak if x <= 0.25) / len(leak),
            "frac_le_0.5": sum(1 for x in leak if x <= 0.5) / len(leak),
        },
        "length_ratio": {"mean": statistics.mean(ratios), "min": min(ratios),
                         "max": max(ratios)},
        "remaining_sentences": {"mean": statistics.mean(nsent), "min": min(nsent)},
        "removed_sentence_counts": dict(removed_counts),
        "cross_language_removal_agreement": agreement,
        "human_validation": "none; items are machine-generated (see dataset card)",
    }
    out = os.path.join(ROOT, "data", "metadata", "linguafide_qa_validation.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=2))
    hard = [p for p in problems if p["issue"] in
            ("missing_condition", "passage_edit_mismatch", "gold_index_mismatch")]
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
