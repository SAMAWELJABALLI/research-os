"""Calibration metrics for multiple-choice predictions.

All functions take arrays of confidence (probability of the chosen option) and
correctness (0/1), plus optionally the probability assigned to the gold option for
proper scoring rules.
"""
from __future__ import annotations

import numpy as np


def _bin_edges_equal_width(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_bins + 1)


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15,
        adaptive: bool = False) -> float:
    """Expected Calibration Error.

    adaptive=False uses equal-width bins on [0, 1]; adaptive=True uses equal-mass
    bins. Both are reported in the paper as a binning sensitivity check.
    """
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if adaptive:
        order = np.argsort(conf)
        groups = np.array_split(order, n_bins)
        total, out = len(conf), 0.0
        for g in groups:
            if len(g) == 0:
                continue
            out += len(g) / total * abs(correct[g].mean() - conf[g].mean())
        return float(out)
    edges = _bin_edges_equal_width(n_bins)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    total, out = len(conf), 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        out += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(out)


def reliability_table(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10):
    edges = _bin_edges_equal_width(n_bins)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({
            "bin": b, "lo": edges[b], "hi": edges[b + 1], "n": int(m.sum()),
            "mean_conf": float(conf[m].mean()) if m.any() else float("nan"),
            "acc": float(correct[m].mean()) if m.any() else float("nan"),
        })
    return rows


def brier_toplabel(conf: np.ndarray, correct: np.ndarray) -> float:
    """Top-label (confidence) Brier score: mean (p_chosen - 1{correct})^2."""
    return float(np.mean((np.asarray(conf) - np.asarray(correct)) ** 2))


def nll_gold(p_gold: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(np.asarray(p_gold, dtype=float), 1e-12, 1.0))))


def accuracy(correct: np.ndarray) -> float:
    return float(np.mean(correct))


def aurc_from_scores(score: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk-coverage curve (lower is better).

    Items are ranked by decreasing score; risk(c) is the error rate among the top
    ceil(c*n) items. The curve is integrated with the trapezoidal rule over the
    discrete coverage grid.
    """
    score = np.asarray(score, dtype=float)
    err = 1.0 - np.asarray(correct, dtype=float)
    order = np.argsort(-score, kind="stable")
    err_sorted = err[order]
    n = len(err_sorted)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err_sorted) / np.arange(1, n + 1)
    return float(np.trapezoid(risk, cov))


def risk_at_coverage(score: np.ndarray, correct: np.ndarray, coverage: float) -> float:
    score = np.asarray(score, dtype=float)
    err = 1.0 - np.asarray(correct, dtype=float)
    n = len(score)
    k = max(1, int(round(coverage * n)))
    order = np.argsort(-score, kind="stable")
    return float(err[order][:k].mean())


def risk_coverage_curve(score: np.ndarray, correct: np.ndarray):
    score = np.asarray(score, dtype=float)
    err = 1.0 - np.asarray(correct, dtype=float)
    order = np.argsort(-score, kind="stable")
    err_sorted = err[order]
    n = len(err_sorted)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(err_sorted) / np.arange(1, n + 1)
    return cov, risk
