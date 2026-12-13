"""E1: language-specific accuracy and calibration.

Produces results/tables/table3_calibration.csv and the per-model reliability data
used for calibration diagrams.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.calibration import (accuracy, brier_toplabel, ece, nll_gold,  # noqa: E402
                                     reliability_table)
from src.metrics.loader import LANG_NAME, available_models, load_main  # noqa: E402
from src.statistics.inference import cluster_bootstrap_ci  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")
os.makedirs(TABLES, exist_ok=True)


def main() -> None:
    rows, reliability = [], {}
    for model in available_models("main"):
        data = load_main(model)
        for lang in data["langs"]:
            d = data[lang]
            if len(d["gold"]) == 0:
                continue
            p_gold = d["probs"][np.arange(len(d["gold"])), d["gold"]]
            ci = cluster_bootstrap_ci(d["correct"], np.arange(len(d["correct"])))
            rows.append({
                "model": model, "language": lang, "language_name": LANG_NAME[lang],
                "n": int(len(d["correct"])),
                "accuracy": accuracy(d["correct"]),
                "acc_ci_low": ci["ci_low"], "acc_ci_high": ci["ci_high"],
                "ece15": ece(d["confidence"], d["correct"], 15),
                "ece15_adaptive": ece(d["confidence"], d["correct"], 15, adaptive=True),
                "brier": brier_toplabel(d["confidence"], d["correct"]),
                "nll": nll_gold(p_gold),
                "mean_confidence": float(d["confidence"].mean()),
                "letter_mass": float(d["letter_mass"].mean()),
                "mean_prompt_tokens": float(d["n_tokens"].mean()),
            })
            reliability[f"{model}|{lang}"] = reliability_table(d["confidence"], d["correct"], 10)
    with open(os.path.join(TABLES, "table3_calibration.csv"), "w") as f:
        keys = list(rows[0])
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(TABLES, "table3_reliability.json"), "w") as f:
        json.dump(reliability, f, indent=1)
    print(f"wrote {len(rows)} rows")
    for r in rows:
        print(f"{r['model']:14s} {r['language_name']:8s} acc={r['accuracy']:.3f} "
              f"ece={r['ece15']:.3f} brier={r['brier']:.3f} nll={r['nll']:.3f} "
              f"conf={r['mean_confidence']:.3f}")


if __name__ == "__main__":
    main()
