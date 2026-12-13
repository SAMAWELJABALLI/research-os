"""Cross-lingual confidence consistency.

The central quantity is the Cross-Lingual Confidence Dispersion (CLCD). For an item
answered in L languages with confidence c_il:

    CLCD_i = 2 / (L(L-1)) * sum_{l<k} |c_il - c_ik|

i.e. the mean absolute pairwise difference, in the spirit of the Gini mean
difference. It is a special case of the mean pairwise distance, so it is not claimed
as a new statistic; what is new is its item-level application to strictly parallel
items, together with the decomposition below.

Two scales are provided. Probability-scale confidence saturates near 1 for
instruction-tuned models, which mechanically compresses CLCD; the centred-logit
scale (logit of the chosen option minus the mean logit) is monotone in the chosen
probability and is used as the saturation-robust variant.
"""
from __future__ import annotations

import numpy as np


def clcd_item(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    L = len(values)
    if L < 2:
        return 0.0
    diffs = np.abs(values[:, None] - values[None, :])
    return float(diffs.sum() / (L * (L - 1)))


def clcd(values_by_language: dict[str, np.ndarray]) -> float:
    """Mean over items of the per-item dispersion. Arrays are aligned by item."""
    mats = np.stack([values_by_language[l] for l in sorted(values_by_language)], axis=1)
    return float(np.mean([clcd_item(row) for row in mats]))


def centred_logit(probs: np.ndarray) -> np.ndarray:
    """logit of the chosen option minus the mean logit across options."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-9, 1 - 1e-9)
    logits = np.log(p) - np.log1p(-p)
    return logits - logits.mean()


def consistency_matrix(preds: dict[str, np.ndarray], langs: list[str]) -> np.ndarray:
    """Fraction of items on which two languages predict the same option."""
    M = np.zeros((len(langs), len(langs)))
    for i, a in enumerate(langs):
        for j, b in enumerate(langs):
            M[i, j] = float(np.mean(preds[a] == preds[b]))
    return M


def answer_agreement_pattern(preds: dict[str, np.ndarray], correct: dict[str, np.ndarray]):
    """Classify each item by the joint correctness pattern across languages.

    Returns counts for: all-correct, all-wrong, mixed, and (separately) all-same-answer.
    """
    langs = sorted(preds)
    C = np.stack([correct[l] for l in langs], axis=1)
    P = np.stack([preds[l] for l in langs], axis=1)
    n = len(C)
    same_answer = np.array([len(set(P[i])) == 1 for i in range(n)])
    return {
        "n": n,
        "all_correct": int((C.sum(1) == C.shape[1]).sum()),
        "all_wrong": int((C.sum(1) == 0).sum()),
        "mixed": int(((C.sum(1) > 0) & (C.sum(1) < C.shape[1])).sum()),
        "all_same_answer": int(same_answer.sum()),
        "all_same_answer_and_correct": int((same_answer & (C.sum(1) == C.shape[1])).sum()),
        "all_same_answer_and_wrong": int((same_answer & (C.sum(1) == 0)).sum()),
    }


def bootstrap_clcd(values_by_language: dict[str, np.ndarray], n_boot: int = 2000,
                   seed: int = 0, clusters: np.ndarray | None = None) -> dict:
    """Bootstrap CI for CLCD, resampling items or whole clusters.

    CLCD is computed per item first, then averaged; resampling the per-item values
    in clusters keeps the correlation between items that share a passage.
    """
    langs = sorted(values_by_language)
    mats = np.stack([values_by_language[l] for l in langs], axis=1)
    per_item = np.array([clcd_item(row) for row in mats])
    rng = np.random.default_rng(seed)
    n = len(per_item)
    if clusters is not None:
        clusters = np.asarray(clusters)
        uniq = np.unique(clusters)
        idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
        boots = np.array([
            per_item[np.concatenate([idx_by_cluster[c] for c in
                                     rng.choice(uniq, len(uniq), replace=True)])].mean()
            for _ in range(n_boot)])
    else:
        boots = np.array([per_item[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return {
        "estimate": float(per_item.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "per_item": per_item,
    }
