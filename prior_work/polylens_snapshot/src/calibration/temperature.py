"""Calibration post-processing: global and language-specific temperature scaling.

Temperature scaling fits a single scalar T on a held-out split by minimising the
negative log-likelihood of the gold option. Language-specific scaling fits one T_l
per language. Both are strictly monotone transformations of the option logits, which
is why they cannot alter within-language risk-coverage curves.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit_temperature(logits: np.ndarray, gold: np.ndarray) -> float:
    """logits: (n, K) raw option logits; gold: (n,) gold indices."""
    logits = np.asarray(logits, dtype=float)
    gold = np.asarray(gold, dtype=int)

    def nll(log_t: float) -> float:
        T = np.exp(log_t)
        lp = _log_softmax(logits / T)
        return float(-lp[np.arange(len(gold)), gold].mean())

    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    return np.exp(_log_softmax(np.asarray(logits, dtype=float) / T))


def fit_language_temperatures(logits: dict[str, np.ndarray], gold: dict[str, np.ndarray],
                              dev_mask: dict[str, np.ndarray]) -> dict[str, float]:
    return {l: fit_temperature(logits[l][dev_mask[l]], gold[l][dev_mask[l]]) for l in sorted(logits)}


def fit_global_temperature(logits: dict[str, np.ndarray], gold: dict[str, np.ndarray],
                           dev_mask: dict[str, np.ndarray]) -> float:
    z = np.concatenate([logits[l][dev_mask[l]] for l in sorted(logits)])
    g = np.concatenate([gold[l][dev_mask[l]] for l in sorted(logits)])
    return fit_temperature(z, g)


def calibrated_probs(logits: np.ndarray, T: float) -> np.ndarray:
    return apply_temperature(logits, T)
