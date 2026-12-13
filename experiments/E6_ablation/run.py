"""E6: ablations.

1. Confidence-extraction method (letter softmax vs full-option sequence likelihood
   vs verbalized confidence) on the subset where all three were collected.
2. ECE binning sensitivity.
3. Language-subset sensitivity of CLCD.
4. Diagnostic: probability mass on the option letters.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.calibration import brier_toplabel, ece  # noqa: E402
from src.metrics.consistency import clcd_item  # noqa: E402
from src.metrics.loader import (LANG_NAME, RAW, available_models, load_main,  # noqa: E402
                                load_evidence)
from scipy.stats import spearmanr  # noqa: E402

from src.statistics.inference import cluster_bootstrap_ci  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")


def auroc(score, label):
    pos, neg = np.asarray(score)[np.asarray(label) == 1], np.asarray(score)[np.asarray(label) == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    d = pos[:, None] - neg[None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def read(task, model):
    p = os.path.join(RAW, f"{task}__{model}.jsonl")
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main() -> None:
    rows = []

    # (1) Confidence extraction methods.
    for model in available_models("main"):
        letter = {(r["item_id"], r["language"]): r for r in read("main", model)}
        for task, key in [("textscore", "text_probs"), ("verbalized", "confidence")]:
            other = {(r["item_id"], r["language"]): r for r in read(task, model)}
            if not other:
                continue
            keys = sorted(set(letter) & set(other))
            for lang in sorted({k[1] for k in keys}):
                kk = [k for k in keys if k[1] == lang]
                corr = np.array([letter[k]["correct"] for k in kk], float)
                conf_l = np.array([letter[k]["confidence"] for k in kk])
                if task == "textscore":
                    conf_o = np.array([max(other[k][key]) for k in kk])
                else:
                    conf_o = np.array([other[k]["confidence"] if other[k]["confidence"] is not None
                                       else np.nan for k in kk])
                ok = ~np.isnan(conf_o)
                if ok.sum() < 10:
                    continue
                rows.append({
                    "model": model, "language": lang, "language_name": LANG_NAME[lang],
                    "comparison": f"letter_vs_{task}", "n": int(ok.sum()),
                    "acc_letter": float(corr[ok].mean()),
                    "acc_other": float(np.array([other[k]["correct"] for k in kk], float)[ok].mean()),
                    "ece_letter": ece(conf_l[ok], corr[ok], 15),
                    "ece_other": ece(conf_o[ok], corr[ok], 15),
                    "auroc_letter": auroc(conf_l[ok], corr[ok]),
                    "auroc_other": auroc(conf_o[ok], corr[ok]),
                    "mean_conf_letter": float(conf_l[ok].mean()),
                    "mean_conf_other": float(np.nanmean(conf_o[ok])),
                    "spearman": float(spearmanr(conf_l[ok], conf_o[ok]).statistic),
                })

    # (2) ECE binning sensitivity + letter-mass diagnostic.
    for model in available_models("main"):
        data = load_main(model)
        for lang in data["langs"]:
            d = data[lang]
            if len(d["gold"]) == 0:
                continue
            rows.append({
                "model": model, "language": lang, "language_name": LANG_NAME[lang],
                "comparison": "binning", "n": int(len(d["correct"])),
                "ece_bins10": ece(d["confidence"], d["correct"], 10),
                "ece_bins15": ece(d["confidence"], d["correct"], 15),
                "ece_bins20": ece(d["confidence"], d["correct"], 20),
                "ece_adaptive15": ece(d["confidence"], d["correct"], 15, adaptive=True),
                "brier": brier_toplabel(d["confidence"], d["correct"]),
                "letter_mass_mean": float(d["letter_mass"].mean()),
                "frac_conf_gt_0.99": float((d["confidence"] > 0.99).mean()),
            })

    # (3) Language-subset sensitivity of CLCD.
    subsets = [["eng_Latn", "fra_Latn"],
               ["eng_Latn", "fra_Latn", "arb_Arab"],
               ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn"],
               ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]]
    for model in available_models("main"):
        data = load_main(model)
        for subset in subsets:
            mats = np.stack([data[l]["confidence"] for l in subset], axis=1)
            per = np.array([clcd_item(r) for r in mats])
            rows.append({
                "model": model, "language": "+".join(s.split("_")[0] for s in subset),
                "language_name": f"L={len(subset)}", "comparison": "language_subset",
                "n": int(len(per)), "clcd_prob": float(per.mean()),
                "clcd_ci_low": float(np.percentile(per, 2.5)),
                "clcd_ci_high": float(np.percentile(per, 97.5)),
            })

    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(TABLES, "table8_ablation.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    print(f"wrote {len(rows)} ablation rows")


if __name__ == "__main__":
    main()
