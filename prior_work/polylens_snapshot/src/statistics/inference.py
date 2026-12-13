"""Statistical utilities: paired bootstrap, cluster bootstrap, McNemar, Holm.

All resampling is done over *items* (not observations), which preserves the pairing
between languages and respects the dependence structure induced by shared passages.
"""
from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0,
                        statistic=None) -> dict:
    """Bootstrap CI for statistic(a) - statistic(b) with items resampled jointly."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert len(a) == len(b)
    stat = statistic or np.mean
    n = len(a)
    rng = np.random.default_rng(seed)
    obs = stat(a) - stat(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = stat(a[idx]) - stat(b[idx])
    return {
        "estimate": float(obs),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_two_sided": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
        "boot": diffs,
    }


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = 5000,
                         seed: int = 0, statistic=None) -> dict:
    stat = statistic or np.mean
    values = np.asarray(values, float)
    uniq = np.unique(clusters)
    idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by_cluster[c] for c in pick])
        boots[i] = stat(values[idx])
    return {"estimate": float(stat(values)),
            "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5))}


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired binary correctness."""
    from scipy.stats import binomtest

    a, b = np.asarray(correct_a, int), np.asarray(correct_b, int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "p": 1.0}
    p = binomtest(n01, n01 + n10, 0.5).pvalue
    return {"n01": n01, "n10": n10, "p": float(p)}


def holm(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[k] = {"p": p, "p_holm": adj, "reject": adj < alpha}
    return out


def cluster_robust_logit(y: np.ndarray, x: np.ndarray, clusters: np.ndarray):
    """Logistic regression of a binary outcome on language dummies, with SEs
    clustered at the item level (shared passages induce dependence across languages)."""
    import pandas as pd
    import statsmodels.api as sm

    df = pd.DataFrame(x)
    df.insert(0, "const", 1.0)
    model = sm.GLM(y, df, family=sm.families.Binomial())
    res = model.fit(cov_type="cluster", cov_kwds={"groups": clusters})
    return res
