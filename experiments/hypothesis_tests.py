"""Tests confirmatoires de H1 à H4 : les 10 paires de langues, écarts signés, Holm.

H1  ECE (15 tranches), IC bootstrap, 171 items.                              (§7)
    Contrôle de précision : McNemar exact sur les mêmes paires.              (§6)
H2  confiance moyenne, items corrects dans les cinq langues.        (§12, 2026-12-29)
H3  risque sélectif à couverture 0,80, score = marge top-1 − top-2, 171 items. (§7.1)
H4  taux d'abstention sous B, McNemar exact apparié ; cellules sans effet écartées
    dans toutes les langues pour garder les items communs.                 (§7, §12.4)

Une hypothèse est soutenue, pour un modèle, si au moins une paire est significative.
Holm porte sur les 10 paires, séparément par modèle et par hypothèse.

    python3 experiments/hypothesis_tests.py
Sorties : results/tables/hypothesis_pairs.csv, results/tables/hypothesis_summary.csv
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.metrics.calibration import ece, risk_at_coverage  # noqa: E402
from src.metrics.loader import (available_models, load_evidence, load_main,  # noqa: E402
                                margin)
from src.statistics.inference import mcnemar  # noqa: E402
from src.statistics.pairwise import signed_pairwise, write_csv  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")
N_BOOT = 5000
PRIMARY_COVERAGE = 0.80
MIN_ITEMS = 10


def _mcnemar_p(values: dict[str, np.ndarray], langs: list[str]) -> dict[str, float]:
    return {f"{a}|{b}": mcnemar(values[a], values[b])["p"]
            for a, b in itertools.combinations(langs, 2)}


def test_h1(data: dict, n_boot: int = N_BOOT) -> list[dict]:
    return signed_pairwise(
        lambda l, i: ece(data[l]["confidence"][i], data[l]["correct"][i], 15),
        data["langs"], data["link"], n_boot, seed=101)


def accuracy_pairs(data: dict, n_boot: int = N_BOOT) -> list[dict]:
    corr = {l: data[l]["correct"] for l in data["langs"]}
    return signed_pairwise(lambda l, i: float(corr[l][i].mean()), data["langs"],
                           data["link"], n_boot, seed=105,
                           pvalues=_mcnemar_p(corr, data["langs"]))


def test_h2(data: dict, n_boot: int = N_BOOT) -> list[dict]:
    langs = data["langs"]
    keep = np.all([data[l]["correct"] == 1 for l in langs], axis=0)
    if keep.sum() < MIN_ITEMS:
        return []
    conf = {l: data[l]["confidence"][keep] for l in langs}
    return signed_pairwise(lambda l, i: float(conf[l][i].mean()), langs,
                           data["link"][keep], n_boot, seed=102)


def test_h3(data: dict, n_boot: int = N_BOOT) -> list[dict]:
    score = {l: margin(data[l]["letter_logits"]) for l in data["langs"]}
    return signed_pairwise(
        lambda l, i: risk_at_coverage(score[l][i], data[l]["correct"][i], PRIMARY_COVERAGE),
        data["langs"], data["link"], n_boot, seed=103)


def test_h4(data: dict, bad_b: set[tuple[str, str]], n_boot: int = N_BOOT) -> list[dict]:
    langs = data["langs"]
    drop = {item for item, lang in bad_b if lang in langs}
    ids = data[(langs[0], "B")]["item_ids"]
    if any(data[(l, "B")]["item_ids"] != ids for l in langs):
        raise ValueError("condition B incomplète : les langues n'ont pas les mêmes items")
    keep = np.array([i not in drop for i in ids])
    abst = {l: data[(l, "B")]["abstained"][keep].astype(float) for l in langs}
    return signed_pairwise(lambda l, i: float(abst[l][i].mean()), langs,
                           data[(langs[0], "B")]["link"][keep], n_boot, seed=104,
                           pvalues=_mcnemar_p(abst, langs))


for _f in (test_h1, test_h2, test_h3, test_h4):
    _f.__test__ = False  # des fonctions d'analyse, pas des tests pytest


def main() -> None:
    from src.metrics.stimuli import ineffective_cells

    pairs, summary = [], []

    def record(model: str, name: str, rows: list[dict]) -> None:
        pairs.extend({"model": model, "test": name, **r} for r in rows)
        k = sum(r["significant"] for r in rows)
        summary.append({"model": model, "test": name, "n": rows[0]["n"] if rows else 0,
                        "n_pairs": len(rows), "n_significant": k,
                        "supported": int(k > 0) if rows else ""})

    for model in available_models("main"):
        data = load_main(model)
        record(model, "H1", test_h1(data))
        record(model, "accuracy", accuracy_pairs(data))
        record(model, "H2", test_h2(data))
        record(model, "H3", test_h3(data))
    evidence = available_models("evidence")
    if evidence:
        bad = ineffective_cells()["B"]
        for model in evidence:
            record(model, "H4", test_h4(load_evidence(model), bad))
    if not summary:
        print("aucun résultat brut : rien à tester")
        return
    write_csv(os.path.join(TABLES, "hypothesis_pairs.csv"), pairs)
    write_csv(os.path.join(TABLES, "hypothesis_summary.csv"), summary)
    for s in summary:
        print(f"{s['model']:14s} {s['test']:9s} n={s['n']:3d} "
              f"paires significatives={s['n_significant']}/{s['n_pairs']}")


if __name__ == "__main__":
    main()
