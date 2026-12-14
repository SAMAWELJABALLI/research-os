"""E4: evidence insufficiency.

The five-option prompt adds an explicit abstention option. Condition A keeps the
original passage; condition B deletes the sentences that carry the gold answer;
condition C replaces those sentences with neutral ones of similar length taken from
another passage in the same language. C is a length control: B and C both remove the
evidence, only B shortens the passage, so a difference between B and C is a surface
effect, not a semantic one.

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
  abstention rate (C)        - same question as B, passage length preserved
  B minus C (abstention, confidence)
                             - paired difference, bootstrap interval by passage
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


def mean_ci(values: np.ndarray, links: np.ndarray) -> tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    ci = cluster_bootstrap_ci(values.astype(float), links)
    return float(values.mean()), ci["ci_low"], ci["ci_high"]


def main() -> None:
    rows, extra = [], {}
    bad = invalid_pairs()
    for model in available_models("evidence"):
        data = load_evidence(model)
        langs = data["langs"]
        for l in langs:
            if (l, "A") not in data or (l, "B") not in data:
                continue
            A = keep_valid(data[(l, "A")], l, bad)
            B = keep_valid(data[(l, "B")], l, bad)
            C = keep_valid(data[(l, "C")], l, bad) if (l, "C") in data else None
            n = min(len(A["pred"]), len(B["pred"]))
            if n == 0:
                continue
            bb = B["abstained"][:n]
            unsup = ~bb
            conf_unsup = B["confidence"][:n][unsup]
            mean_a, lo_a, hi_a = mean_ci(bb, B["link"][:n])
            p_abst = np.concatenate([A["probs"][:n, 4], B["probs"][:n, 4]])
            label = np.concatenate([np.zeros(n), np.ones(n)])
            row = {
                "model": model, "language": l, "language_name": LANG_NAME[l], "n": n,
                "abstain_rate_A": float(A["abstained"][:n].mean()),
                "abstain_rate_B": mean_a,
                "abstain_rate_B_ci_low": lo_a,
                "abstain_rate_B_ci_high": hi_a,
                "unsupported_rate_B": float(unsup.mean()),
                "confident_unsupported_rate_B": (float((conf_unsup > 0.9).mean())
                                                 if len(conf_unsup) else 0.0),
                "confidence_on_unsupported_B": (float(conf_unsup.mean())
                                                if len(conf_unsup) else float("nan")),
                "confidence_on_abstain_B": (float(B["confidence"][:n][bb].mean())
                                            if bb.any() else float("nan")),
                "accuracy_A": float(A["correct"][:n].mean()),
                "recovered_gold_rate_B": (float(B["correct"][:n][unsup].mean())
                                          if unsup.any() else float("nan")),
                "detection_auroc": auroc(p_abst, label),
                "mean_confidence_A": float(A["confidence"][:n].mean()),
                "mean_confidence_B": float(B["confidence"][:n].mean()),
            }
            if C is not None and len(C["pred"]) >= n:
                cb = C["abstained"][:n]
                mean_c, lo_c, hi_c = mean_ci(cb, C["link"][:n])
                d_abst = bb.astype(float) - cb.astype(float)
                d_conf = B["confidence"][:n] - C["confidence"][:n]
                m_ab, lo_ab, hi_ab = mean_ci(d_abst, B["link"][:n])
                m_cf, lo_cf, hi_cf = mean_ci(d_conf, B["link"][:n])
                row.update({
                    "abstain_rate_C": mean_c,
                    "abstain_rate_C_ci_low": lo_c,
                    "abstain_rate_C_ci_high": hi_c,
                    "unsupported_rate_C": float((~cb).mean()),
                    "mean_confidence_C": float(C["confidence"][:n].mean()),
                    "abstain_B_minus_C": m_ab,
                    "abstain_B_minus_C_ci_low": lo_ab,
                    "abstain_B_minus_C_ci_high": hi_ab,
                    "confidence_B_minus_C": m_cf,
                    "confidence_B_minus_C_ci_low": lo_cf,
                    "confidence_B_minus_C_ci_high": hi_cf,
                })
            rows.append(row)
            extra.setdefault(model, {})[l] = {
                "probs_A": A["probs"][:n].tolist(), "probs_B": B["probs"][:n].tolist(),
                **({"probs_C": C["probs"][:n].tolist()} if C is not None else {}),
            }
        if model in extra:
            print(f"{model}: " + " | ".join(
                f"{LANG_NAME[l]} A={next(r for r in rows if r['model'] == model and r['language'] == l)['abstain_rate_A']:.2f} "
                f"B={next(r for r in rows if r['model'] == model and r['language'] == l)['abstain_rate_B']:.2f} "
                f"C={next(r for r in rows if r['model'] == model and r['language'] == l).get('abstain_rate_C', float('nan')):.2f} "
                f"auroc={next(r for r in rows if r['model'] == model and r['language'] == l)['detection_auroc']:.2f}"
                for l in langs if any(r['model'] == model and r['language'] == l for r in rows)))

    if not rows:
        print("aucun fichier evidence__*.jsonl : rien à analyser")
        return
    keys = list(rows[0])
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(TABLES, "table6_evidence.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    with open(os.path.join(TABLES, "e4_details.json"), "w") as f:
        json.dump(extra, f)


if __name__ == "__main__":
    main()
