"""E5: calibration interventions and their (non-)effect on decisions.

Global and language-specific temperature scaling are fitted on the dev split and
evaluated on the test split. Because both are strictly monotone transformations of
the option logits within each language, the per-language risk-coverage curve must be
unchanged; the experiment checks this empirically rather than assuming it.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.calibration.temperature import (apply_temperature, fit_global_temperature,  # noqa: E402
                                         fit_language_temperatures)
from src.metrics.calibration import (aurc_from_scores, brier_toplabel, ece,  # noqa: E402
                                     nll_gold, risk_at_coverage)
from src.metrics.consistency import centred_logit, clcd_item  # noqa: E402
from src.metrics.loader import LANG_NAME, available_models, dev_test_split, load_main  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")


def conf_from_probs(p: np.ndarray) -> np.ndarray:
    return p.max(axis=1)


def clcd_of(probs: dict[str, np.ndarray], mask: np.ndarray) -> float:
    langs = sorted(probs)
    mats = np.stack([conf_from_probs(probs[l])[mask] for l in langs], axis=1)
    return float(np.mean([clcd_item(r) for r in mats]))


def clcd_logit_of(probs: dict[str, np.ndarray], mask: np.ndarray) -> float:
    langs = sorted(probs)
    mats = []
    for l in langs:
        p = probs[l][mask]
        c = np.array([centred_logit(x)[int(np.argmax(x))] for x in p])
        mats.append(c)
    M = np.stack(mats, axis=1)
    return float(np.mean([clcd_item(r) for r in M]))


def main() -> None:
    rows = []
    for model in available_models("main"):
        data = load_main(model)
        langs = data["langs"]
        split = dev_test_split(data["item_ids"])
        dev, test = split["dev"], split["test"]
        logits = {l: data[l]["letter_logits"] for l in langs}
        gold = {l: data[l]["gold"] for l in langs}
        correct = {l: data[l]["correct"] for l in langs}
        dmask = {l: dev for l in langs}

        T_glob = fit_global_temperature(logits, gold, dmask)
        T_lang = fit_language_temperatures(logits, gold, dmask)

        variants = {
            "none": {l: np.exp(logits[l] - logits[l].max(1, keepdims=True))
                     / np.exp(logits[l] - logits[l].max(1, keepdims=True)).sum(1, keepdims=True)
                     for l in langs},
            "global": {l: apply_temperature(logits[l], T_glob) for l in langs},
            "language": {l: apply_temperature(logits[l], T_lang[l]) for l in langs},
        }
        for name, probs in variants.items():
            for l in langs:
                conf = conf_from_probs(probs[l])[test]
                corr = correct[l][test]
                pg = probs[l][test][np.arange(test.sum()), gold[l][test]]
                rows.append({
                    "model": model, "language": l, "language_name": LANG_NAME[l],
                    "variant": name, "temperature": (T_glob if name == "global"
                                                     else T_lang[l] if name == "language" else 1.0),
                    "ece15": ece(conf, corr, 15),
                    "brier": brier_toplabel(conf, corr),
                    "nll": nll_gold(pg),
                    "clcd_prob": clcd_of(probs, test),
                    "clcd_logit": clcd_logit_of(probs, test),
                    "aurc": aurc_from_scores(conf, corr),
                    "risk_at_0.7": risk_at_coverage(conf, corr, 0.7),
                })
        print(f"{model}: T_global={T_glob:.2f} T_lang=" +
              " ".join(f"{l.split('_')[0]}={T_lang[l]:.2f}" for l in langs))

    keys = list(rows[0])
    with open(os.path.join(TABLES, "table7_interventions.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
