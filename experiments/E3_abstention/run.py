"""E3: selective prediction and abstention fairness.

Produces
    results/tables/table5_selective.csv   per model/language risk at matched coverage,
                                          AURC, and coverage/risk under each policy
    results/tables/e3_curves.json         risk-coverage curves for plotting
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.calibration import aurc_from_scores, risk_at_coverage  # noqa: E402
from src.metrics.loader import (LANG_NAME, available_models, dev_test_split,  # noqa: E402
                                 load_main, margin)
from src.selective_prediction.core import (aurc, curves, evaluate_policy,  # noqa: E402
                                            language_thresholds, matched_coverage_risks,
                                            random_abstention_baseline, shared_threshold)

TABLES = os.path.join(ROOT, "results", "tables")
# 0,80 est la couverture principale (§7.1) ; les autres sont descriptives.
# Le test de H3 est dans experiments/hypothesis_tests.py.
COVERAGES = [0.5, 0.7, 0.8, 0.9]
TARGET = 0.7


def boot_risk_gap(scores: dict, correct: dict, mask: dict, coverage: float,
                  n_boot: int = 5000, seed: int = 0) -> dict:
    langs = sorted(scores)
    n = len(next(iter(mask.values())))
    base = {l: risk_at_coverage(scores[l][mask[l]], correct[l][mask[l]], coverage) for l in langs}
    gap = max(base.values()) - min(base.values())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        # One resampling of items, shared by every language: the design is paired, so
        # resampling languages independently would overstate the variability of the gap.
        idx = rng.integers(0, n, n)
        r = []
        for l in langs:
            sel = idx[mask[l][idx]]
            r.append(risk_at_coverage(scores[l][sel], correct[l][sel], coverage))
        boots.append(max(r) - min(r))
    return {"gap": float(gap), "ci_low": float(np.percentile(boots, 2.5)),
            "ci_high": float(np.percentile(boots, 97.5)), "per_language": base}


def main() -> None:
    rows, curve_out, policy_out = [], {}, {}
    for model in available_models("main"):
        data = load_main(model)
        langs = data["langs"]
        split = dev_test_split(data["item_ids"])
        mask = {l: split["test"] for l in langs}
        dev_mask = {l: split["dev"] for l in langs}
        # Score = top-1 minus top-2 option logit. Under temperature scaling this is
        # monotone in the same statistic, which is what makes the invariance in E5 testable.
        scores = {l: margin(data[l]["letter_logits"]) for l in langs}
        msp = {l: data[l]["probs"].max(axis=1) for l in langs}
        correct = {l: data[l]["correct"] for l in langs}

        # Couverture appariée, AURC et courbes n'ajustent rien : 171 items (§6.1).
        # Seules les politiques à seuil utilisent la partition dev/test.
        full = {l: np.ones(data["n_items"], dtype=bool) for l in langs}
        a = aurc(scores, correct, full)
        a_msp = aurc(msp, correct, full)
        cvg = curves(scores, correct, full)
        curve_out[model] = {l: {"coverage": cvg[l][0].tolist(), "risk": cvg[l][1].tolist()}
                            for l in langs}

        for cov in COVERAGES:
            g = boot_risk_gap(scores, correct, full, cov, seed=11)
            for l in langs:
                rows.append({
                    "model": model, "language": l, "language_name": LANG_NAME[l],
                    "coverage": cov, "selective_risk": g["per_language"][l],
                    "aurc": a[l], "aurc_msp": a_msp[l],
                    "risk_gap": g["gap"], "gap_ci_low": g["ci_low"],
                    "gap_ci_high": g["ci_high"], "policy": "matched_coverage",
                })

        # Threshold policies: fit on dev, evaluate on test.
        tau_shared = shared_threshold(scores, dev_mask, TARGET)
        tau_lang = language_thresholds(scores, dev_mask, TARGET)
        pol_shared = evaluate_policy(scores, correct, mask, {l: tau_shared for l in langs})
        pol_lang = evaluate_policy(scores, correct, mask, tau_lang)
        rnd = random_abstention_baseline(correct, mask, TARGET, seed=5)
        policy_out[model] = {"tau_shared": tau_shared, "tau_language": tau_lang,
                             "shared": pol_shared, "language_specific": pol_lang,
                             "random": rnd}
        for pol_name, pol in [("shared_threshold", pol_shared),
                              ("language_threshold", pol_lang)]:
            for l in langs:
                rows.append({
                    "model": model, "language": l, "language_name": LANG_NAME[l],
                    "coverage": pol[l]["coverage"], "selective_risk": pol[l]["selective_risk"],
                    "aurc": a[l], "aurc_msp": a_msp[l],
                    "risk_gap": pol["_summary"]["risk_gap"],
                    "gap_ci_low": "", "gap_ci_high": "", "policy": pol_name,
                })
        for l in langs:
            rows.append({
                "model": model, "language": l, "language_name": LANG_NAME[l],
                "coverage": TARGET, "selective_risk": rnd[l], "aurc": a[l],
                "aurc_msp": a_msp[l],
                "risk_gap": max(rnd.values()) - min(rnd.values()),
                "gap_ci_low": "", "gap_ci_high": "", "policy": "random",
            })
        print(f"{model}: AURC " + " ".join(f"{l.split('_')[0]}={a[l]:.3f}" for l in langs)
              + f" | matched-cov0.7 gap={policy_out[model]['shared']['_summary']['risk_gap']:.3f}"
              + f" | shared cov gap={pol_shared['_summary']['coverage_gap']:.3f}"
              + f" | LS cov gap={pol_lang['_summary']['coverage_gap']:.3f}")

    keys = list(rows[0])
    with open(os.path.join(TABLES, "table5_selective.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(TABLES, "e3_curves.json"), "w") as f:
        json.dump(curve_out, f)
    with open(os.path.join(TABLES, "e3_policies.json"), "w") as f:
        json.dump(policy_out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
