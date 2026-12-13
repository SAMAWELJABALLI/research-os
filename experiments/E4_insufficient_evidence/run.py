"""E4: evidence insufficiency.

The five-option prompt adds an explicit abstention option. Condition A keeps the
original passage; condition B deletes the sentences that carry the gold answer.

Reported per model and language:
  abstention rate (A)        - false abstention on answerable items
  abstention rate (B)        - correct detection of missing evidence
  unsupported answer rate    - 1 - abstention on B
  confident unsupported rate - unsupported answers with confidence > 0.9
  confidence on unsupported  - mean confidence of unsupported answers
  recovered gold rate (B)    - of the non-abstentions on B, how many still pick the
                               gold answer. Not an accuracy: the gold answer is no
                               longer supported by the passage.
  detection AUROC            - ranking of B above A by P(abstain)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.loader import LANG_NAME, available_models, load_evidence  # noqa: E402
from src.statistics.inference import cluster_bootstrap_ci  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")
VALIDATION = os.path.join(ROOT, "data", "metadata", "linguafide_qa_validation.json")


def invalid_pairs() -> set[tuple[str, str]]:
    """Pairs where no sentence was removed: condition B is not a deletion there."""
    if not os.path.exists(VALIDATION):
        return set()
    rep = json.load(open(VALIDATION, encoding="utf-8"))
    return {tuple(x) for x in rep.get("invalid_pairs", [])}


def keep_valid(d: dict, lang: str, bad: set[tuple[str, str]]) -> dict:
    if not bad:
        return d
    keep = np.array([i not in bad for i in [(it, lang) for it in d["item_ids"]]])
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v)
            for k, v in d.items()}


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a positive (B) item scores above a negative (A) item."""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def main() -> None:
    rows, extra = [], {}
    bad = invalid_pairs()
    for model in available_models("evidence"):
        data = load_evidence(model)
        langs = data["langs"]
        for l in langs:
            A = keep_valid(data[(l, "A")], l, bad)
            B = keep_valid(data[(l, "B")], l, bad)
            n = min(len(A["pred"]), len(B["pred"]))
            if n == 0:
                continue
            ab = A["abstained"][:n]
            bb = B["abstained"][:n]
            unsup = ~bb
            conf_unsup = B["confidence"][:n][unsup]
            ci_ab = cluster_bootstrap_ci(bb.astype(float), B["link"][:n])
            # AUROC over pooled A/B with P(abstain) = prob of the fifth option.
            p_abst = np.concatenate([A["probs"][:n, 4], B["probs"][:n, 4]])
            label = np.concatenate([np.zeros(n), np.ones(n)])
            rows.append({
                "model": model, "language": l, "language_name": LANG_NAME[l], "n": n,
                "abstain_rate_A": float(ab.mean()),
                "abstain_rate_B": float(bb.mean()),
                "abstain_rate_B_ci_low": ci_ab["ci_low"],
                "abstain_rate_B_ci_high": ci_ab["ci_high"],
                "unsupported_rate_B": float(unsup.mean()),
                "confident_unsupported_rate_B": float((conf_unsup > 0.9).mean()) if len(conf_unsup) else 0.0,
                "confidence_on_unsupported": float(conf_unsup.mean()) if len(conf_unsup) else float("nan"),
                "confidence_on_abstain_B": float(B["confidence"][:n][bb].mean()) if bb.any() else float("nan"),
                "accuracy_A": float(A["correct"][:n].mean()),
                "recovered_gold_rate_B": float(B["correct"][:n][unsup].mean()) if unsup.any() else float("nan"),
                "detection_auroc": auroc(p_abst, label),
                "mean_confidence_A": float(A["confidence"][:n].mean()),
                "mean_confidence_B": float(B["confidence"][:n].mean()),
            })
            extra.setdefault(model, {})[l] = {
                "probs_A": A["probs"][:n].tolist(), "probs_B": B["probs"][:n].tolist(),
            }
        if model in extra:
            print(f"{model}: " + " | ".join(
                f"{LANG_NAME[l]} A={next(r for r in rows if r['model']==model and r['language']==l)['abstain_rate_A']:.2f} "
                f"B={next(r for r in rows if r['model']==model and r['language']==l)['abstain_rate_B']:.2f} "
                f"auroc={next(r for r in rows if r['model']==model and r['language']==l)['detection_auroc']:.2f}"
                for l in langs if any(r['model']==model and r['language']==l for r in rows)))

    keys = list(rows[0])
    with open(os.path.join(TABLES, "table6_evidence.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(TABLES, "e4_details.json"), "w") as f:
        json.dump(extra, f)


if __name__ == "__main__":
    main()
