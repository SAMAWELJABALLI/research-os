"""Selective prediction: risk-coverage analysis and threshold policies.

A key property used in the paper: any strictly monotone transformation of the
confidence score, applied within a language, leaves that language's risk-coverage
curve unchanged. Global and language-specific temperature scaling are such
transformations, so they can change *coverage* under a shared threshold but cannot
change the selective risk at a given coverage. The code below measures both.
"""
from __future__ import annotations

import numpy as np

from src.metrics.calibration import risk_at_coverage, risk_coverage_curve


def _quantile_threshold(score: np.ndarray, coverage: float) -> float:
    """Threshold that keeps approximately `coverage` of items (higher score kept)."""
    return float(np.quantile(score, 1.0 - coverage, method="lower"))


def shared_threshold(scores: dict[str, np.ndarray], dev_mask: dict[str, np.ndarray],
                     target_coverage: float) -> float:
    pooled = np.concatenate([scores[l][dev_mask[l]] for l in sorted(scores)])
    return _quantile_threshold(pooled, target_coverage)


def language_thresholds(scores: dict[str, np.ndarray], dev_mask: dict[str, np.ndarray],
                        target_coverage: float) -> dict[str, float]:
    return {l: _quantile_threshold(scores[l][dev_mask[l]], target_coverage)
            for l in sorted(scores)}


def evaluate_policy(scores: dict[str, np.ndarray], correct: dict[str, np.ndarray],
                    test_mask: dict[str, np.ndarray], thresholds: dict[str, float]) -> dict:
    out = {}
    for l in sorted(scores):
        s, c, m = scores[l][test_mask[l]], correct[l][test_mask[l]], None  # noqa: F841
        keep = s >= thresholds[l]
        cov = float(keep.mean()) if len(keep) else 0.0
        risk = float((1 - c[keep]).mean()) if keep.any() else float("nan")
        out[l] = {"coverage": cov, "selective_risk": risk, "n_kept": int(keep.sum()),
                  "n": int(len(keep))}
    risks = [v["selective_risk"] for v in out.values() if not np.isnan(v["selective_risk"])]
    covs = [v["coverage"] for v in out.values()]
    out["_summary"] = {
        "risk_gap": float(max(risks) - min(risks)) if risks else float("nan"),
        "coverage_gap": float(max(covs) - min(covs)),
        "mean_risk": float(np.mean(risks)) if risks else float("nan"),
        "mean_coverage": float(np.mean(covs)),
    }
    return out


def matched_coverage_risks(scores: dict[str, np.ndarray], correct: dict[str, np.ndarray],
                           test_mask: dict[str, np.ndarray], coverage: float) -> dict[str, float]:
    """Risk at a common coverage, read off each language's own test curve.

    This requires no threshold fitting: it is a property of the score ranking.
    """
    return {l: risk_at_coverage(scores[l][test_mask[l]], correct[l][test_mask[l]], coverage)
            for l in sorted(scores)}


def curves(scores: dict[str, np.ndarray], correct: dict[str, np.ndarray],
           test_mask: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {l: risk_coverage_curve(scores[l][test_mask[l]], correct[l][test_mask[l]])
            for l in sorted(scores)}


def aurc(scores: dict[str, np.ndarray], correct: dict[str, np.ndarray],
         test_mask: dict[str, np.ndarray]) -> dict[str, float]:
    from src.metrics.calibration import aurc_from_scores

    return {l: aurc_from_scores(scores[l][test_mask[l]], correct[l][test_mask[l]])
            for l in sorted(scores)}


def random_abstention_baseline(correct: dict[str, np.ndarray],
                               test_mask: dict[str, np.ndarray], coverage: float,
                               seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    out = {}
    for l in sorted(correct):
        c = correct[l][test_mask[l]]
        k = max(1, int(round(coverage * len(c))))
        idx = rng.choice(len(c), k, replace=False)
        out[l] = float((1 - c[idx]).mean())
    return out
