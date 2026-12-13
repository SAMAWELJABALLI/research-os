"""Statistical utilities: paired bootstrap, cluster bootstrap, McNemar, Holm.

Resampling units are explicit. `paired_bootstrap_ci` and `cluster_bootstrap_ci` both
accept a `clusters` argument; when given, whole clusters are resampled and every
observation of a drawn cluster is kept. This is what makes the intervals valid when
several items share a passage (Belebele has 900 questions over 488 passages). In
LINGUAFIDE-QA one item is kept per passage, so the two modes coincide there — but
the clustering is still passed, so the intervals stay correct if the sample changes.
"""
from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0,
                        statistic=None, clusters: np.ndarray | None = None) -> dict:
    """Bootstrap CI for statistic(a) - statistic(b), resampling items or clusters.

    `a` and `b` are paired observation by observation. If `clusters` is given, the
    unit of resampling is the cluster, which keeps `a` and `b` paired and accounts
    for the correlation between observations that share a cluster.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert len(a) == len(b)
    stat = statistic or np.mean
    n = len(a)
    rng = np.random.default_rng(seed)
    obs = stat(a) - stat(b)
    if clusters is not None:
        clusters = np.asarray(clusters)
        assert len(clusters) == n
        uniq = np.unique(clusters)
        idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
        draws = [np.concatenate([idx_by_cluster[c] for c in
                                 rng.choice(uniq, len(uniq), replace=True)])
                 for _ in range(n_boot)]
    else:
        draws = [rng.integers(0, n, n) for _ in range(n_boot)]
    diffs = np.empty(n_boot)
    for i, idx in enumerate(draws):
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
    """Bootstrap CI for a single statistic, resampling whole clusters."""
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


def two_sample_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0,
                            statistic=None, clusters_a: np.ndarray | None = None,
                            clusters_b: np.ndarray | None = None) -> dict:
    """CI for statistic(a) - statistic(b) when the two groups are independent.

    Used when the groups do not share items (for instance retained versus excluded
    items in the construction filter), so no pairing is available.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    stat = statistic or np.mean
    rng = np.random.default_rng(seed)

    def draws(values, clusters):
        n = len(values)
        if clusters is None:
            return [values[rng.integers(0, n, n)] for _ in range(n_boot)]
        clusters = np.asarray(clusters)
        uniq = np.unique(clusters)
        idx_by_cluster = {c: np.where(clusters == c)[0] for c in uniq}
        return [values[np.concatenate([idx_by_cluster[c] for c in
                                       rng.choice(uniq, len(uniq), replace=True)])]
                for _ in range(n_boot)]

    da, db = draws(a, clusters_a), draws(b, clusters_b)
    diffs = np.array([stat(x) - stat(y) for x, y in zip(da, db)])
    return {
        "estimate": float(stat(a) - stat(b)),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_two_sided": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
    }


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
