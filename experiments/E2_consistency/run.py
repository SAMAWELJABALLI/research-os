"""E2: cross-lingual confidence consistency on strictly parallel items.

Produces
    results/tables/table4_consistency.csv      per model: CLCD (prob, logit), subsets
    results/tables/table4_pairwise.csv         mean absolute confidence difference
                                               for every language pair
    results/tables/e2_item_level.csv           per-item CLCD and correctness pattern
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.consistency import (answer_agreement_pattern, bootstrap_clcd,  # noqa: E402
                                     centred_logit, clcd_item, consistency_matrix)
from src.metrics.loader import LANG_NAME, available_models, load_main  # noqa: E402
from src.statistics.inference import paired_bootstrap_ci  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")


def logit_conf(probs: np.ndarray) -> np.ndarray:
    return np.array([centred_logit(p)[int(np.argmax(p))] for p in probs])


def main() -> None:
    summary, pairwise, item_rows, matrices = [], [], [], {}
    for model in available_models("main"):
        data = load_main(model)
        langs = data["langs"]
        prob = {l: data[l]["confidence"] for l in langs}
        logit = {l: logit_conf(data[l]["probs"]) for l in langs}
        pred = {l: data[l]["pred"] for l in langs}
        corr = {l: data[l]["correct"] for l in langs}

        clcd_p = bootstrap_clcd(prob, n_boot=2000, seed=1, clusters=data["link"])
        clcd_l = bootstrap_clcd(logit, n_boot=2000, seed=1, clusters=data["link"])
        pat = answer_agreement_pattern(pred, corr)

        # Subsets defined on the joint correctness / answer pattern.
        C = np.stack([corr[l] for l in langs], axis=1)
        P = np.stack([pred[l] for l in langs], axis=1)
        same = np.array([len(set(P[i])) == 1 for i in range(len(P))])
        allc = C.sum(1) == len(langs)
        allw = C.sum(1) == 0
        mixed = ~allc & ~allw

        def sub_clcd(mask, values):
            if mask.sum() < 5:
                return float("nan"), float("nan"), float("nan")
            mats = np.stack([values[l][mask] for l in langs], axis=1)
            per = np.array([clcd_item(r) for r in mats])
            rng = np.random.default_rng(2)
            boots = np.array([per[rng.integers(0, len(per), len(per))].mean()
                              for _ in range(1500)])
            return float(per.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

        sub = {}
        for name, mask in [("all_correct", allc), ("all_wrong", allw), ("mixed", mixed),
                           ("same_answer", same),
                           ("same_answer_and_correct", same & allc),
                           ("same_answer_and_wrong", same & allw)]:
            sub[name] = {"n": int(mask.sum()), "clcd_prob": sub_clcd(mask, prob),
                         "clcd_logit": sub_clcd(mask, logit)}

        # Confidence gap relative to English, paired over items.
        gaps = {}
        for l in langs:
            if l == "eng_Latn":
                continue
            r = paired_bootstrap_ci(logit[l], logit["eng_Latn"], n_boot=2000, seed=3,
                                    clusters=data["link"])
            gaps[l] = {"gap": r["estimate"], "ci_low": r["ci_low"],
                       "ci_high": r["ci_high"], "p": r["p_two_sided"]}

        summary.append({
            "model": model, "n_items": data["n_items"],
            "clcd_prob": clcd_p["estimate"], "clcd_prob_low": clcd_p["ci_low"],
            "clcd_prob_high": clcd_p["ci_high"],
            "clcd_logit": clcd_l["estimate"], "clcd_logit_low": clcd_l["ci_low"],
            "clcd_logit_high": clcd_l["ci_high"],
            **{f"pattern_{k}": v for k, v in pat.items()},
            **{f"sub_{k}_n": v["n"] for k, v in sub.items()},
            **{f"sub_{k}_clcd_prob": v["clcd_prob"][0] for k, v in sub.items()},
            **{f"sub_{k}_clcd_prob_low": v["clcd_prob"][1] for k, v in sub.items()},
            **{f"sub_{k}_clcd_prob_high": v["clcd_prob"][2] for k, v in sub.items()},
            **{f"sub_{k}_clcd_logit": v["clcd_logit"][0] for k, v in sub.items()},
            **{f"gap_{l}": gaps[l]["gap"] for l in gaps},
        })

        # Pairwise mean absolute difference.
        for i, a in enumerate(langs):
            for b in langs[i + 1:]:
                pairwise.append({
                    "model": model, "lang_a": a, "lang_b": b,
                    "mad_prob": float(np.mean(np.abs(prob[a] - prob[b]))),
                    "mad_logit": float(np.mean(np.abs(logit[a] - logit[b]))),
                    "same_answer_rate": float(np.mean(pred[a] == pred[b])),
                })

        matrices[model] = {
            "answer_agreement": consistency_matrix(pred, langs).tolist(),
            "langs": langs,
        }
        for i, iid in enumerate(data["item_ids"]):
            item_rows.append({
                "model": model, "item_id": iid,
                "clcd_prob": clcd_item([prob[l][i] for l in langs]),
                "clcd_logit": clcd_item([logit[l][i] for l in langs]),
                "all_correct": int(allc[i]), "all_wrong": int(allw[i]),
                "same_answer": int(same[i]),
                "n_correct": int(C[i].sum()),
                **{f"pred_{l}": int(pred[l][i]) for l in langs},
                **{f"conf_{l}": float(prob[l][i]) for l in langs},
            })

    def dump(rows, name):
        keys = list(rows[0])
        with open(os.path.join(TABLES, name), "w") as f:
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in keys) + "\n")

    dump(summary, "table4_consistency.csv")
    dump(pairwise, "table4_pairwise.csv")
    dump(item_rows, "e2_item_level.csv")
    with open(os.path.join(TABLES, "e2_matrices.json"), "w") as f:
        json.dump(matrices, f, indent=1)

    for r in summary:
        print(f"{r['model']:14s} CLCD_prob={r['clcd_prob']:.4f} "
              f"[{r['clcd_prob_low']:.4f},{r['clcd_prob_high']:.4f}] "
              f"CLCD_logit={r['clcd_logit']:.3f} "
              f"same-answer&correct n={r['sub_same_answer_and_correct_n']} "
              f"clcd={r['sub_same_answer_and_correct_clcd_logit']:.3f}")


if __name__ == "__main__":
    main()
