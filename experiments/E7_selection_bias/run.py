"""E7 — selection bias: are the 171 retained items easier than the 229 excluded?

The construction filters items twice (gold answer locatable, then the
transformation must succeed in five languages). If the filter keeps easy items,
every number in the paper is conditional on it, so the comparison is reported.

This is a validity check, not a test of H1-H5: results are reported, not adjusted.

Requires a `main` run covering both groups:
    python3 src/inference/run.py --task main --subset all --n_items 400 ...

Output: results/tables/selection_bias.csv
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.loader import (LANGS, LANG_NAME, available_models,  # noqa: E402
                                load_main, selection_sets)
from src.statistics.inference import two_sample_bootstrap_ci  # noqa: E402


def holm(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(ordered), {}, 0.0
    for rank, (k, p) in enumerate(ordered):
        running = max(running, min(1.0, p * (m - rank)))
        out[k] = running
    return out


def main() -> None:
    sets = selection_sets()
    if not sets["excluded"]:
        print("aucun item écarté : lancer la tâche main avec --subset all")
        return

    rows = []
    for model in available_models("main"):
        data = load_main(model, langs=LANGS, subset="all")
        ids = data["item_ids"]
        mask_r = np.array([i in sets["retained"] for i in ids])
        mask_e = np.array([i in sets["excluded"] for i in ids])
        if not mask_r.any() or not mask_e.any():
            print(f"{model} : un des deux groupes manque dans les résultats, ignoré")
            continue

        results, pvals = {}, {}
        link = data["link"]
        for lang in LANGS:
            c = data[lang]["correct"]
            results[lang] = two_sample_bootstrap_ci(
                c[mask_r], c[mask_e], n_boot=5000, seed=7,
                clusters_a=link[mask_r], clusters_b=link[mask_e])
            pvals[lang] = results[lang]["p_two_sided"]
        adjusted = holm(pvals)

        for lang in LANGS:
            c, d = data[lang]["correct"], results[lang]
            rows.append({
                "model": model, "language": LANG_NAME[lang],
                "n_retained": int(mask_r.sum()),
                "acc_retained": round(float(c[mask_r].mean()), 4),
                "n_excluded": int(mask_e.sum()),
                "acc_excluded": round(float(c[mask_e].mean()), 4),
                "diff": round(d["estimate"], 4),
                "diff_ci_low": round(d["ci_low"], 4),
                "diff_ci_high": round(d["ci_high"], 4),
                "p": round(d["p_two_sided"], 6),
                "p_holm": round(adjusted[lang], 6),
                "ci_excludes_zero": bool(d["ci_low"] > 0 or d["ci_high"] < 0),
            })

    if not rows:
        print("aucun résultat exploitable : lancer la tâche main d'abord")
        return

    out_dir = os.path.join(ROOT, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "selection_bias.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"écrit {os.path.relpath(path, ROOT)} ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
