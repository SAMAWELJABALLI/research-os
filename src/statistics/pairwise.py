"""Comparaisons deux à deux entre langues : estimation signée, IC, Holm.

Les écarts absolus moyens et les écarts max − min ne sont jamais négatifs : leur
intervalle bootstrap exclut zéro presque automatiquement, donc ils ne testent rien.
Ici chaque paire (a, b) porte un écart **signé**, statistique(a) − statistique(b), qui
peut être nul. Les items sont rééchantillonnés une fois pour toutes les langues, par
passage, ce qui conserve l'appariement. Holm porte sur toutes les paires.
"""
from __future__ import annotations

import itertools
from typing import Callable

import numpy as np

from src.statistics.inference import holm


def signed_pairwise(stat: Callable[[str, np.ndarray], float], langs: list[str],
                    clusters: np.ndarray, n_boot: int = 5000, seed: int = 0,
                    alpha: float = 0.05,
                    pvalues: dict[str, float] | None = None) -> list[dict]:
    """`stat(langue, indices)` calcule la statistique sur les items tirés.

    Sans `pvalues`, p est la p-valeur bootstrap bilatérale (k + 1) / (B + 1), qui ne
    vaut jamais zéro. Une paire est retenue si son IC à 95 % exclut zéro **et** si p
    survit à Holm (§6).
    """
    clusters = np.asarray(clusters)
    n = len(clusters)
    if n == 0:
        return []
    members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    everyone = np.arange(n)
    est = {l: stat(l, everyone) for l in langs}
    draws = {l: np.empty(n_boot) for l in langs}
    for b in range(n_boot):
        idx = np.concatenate([members[k] for k in
                              rng.integers(0, len(members), len(members))])
        for l in langs:
            draws[l][b] = stat(l, idx)

    rows, boot_p = [], {}
    for a, b in itertools.combinations(langs, 2):
        d = draws[a] - draws[b]
        k = min(int((d <= 0).sum()), int((d >= 0).sum()))
        key = f"{a}|{b}"
        boot_p[key] = min(1.0, 2 * (k + 1) / (n_boot + 1))
        rows.append({"lang_a": a, "lang_b": b, "n": n, "value_a": est[a],
                     "value_b": est[b], "diff": est[a] - est[b],
                     "ci_low": float(np.percentile(d, 2.5)),
                     "ci_high": float(np.percentile(d, 97.5))})
    adjusted = holm(pvalues if pvalues is not None else boot_p, alpha)
    for r in rows:
        h = adjusted[f"{r['lang_a']}|{r['lang_b']}"]
        r["p"], r["p_holm"] = h["p"], h["p_holm"]
        r["significant"] = int(h["reject"] and (r["ci_low"] > 0 or r["ci_high"] < 0))
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    import csv
    import os

    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
