"""E0 — pilot: estimate pi, check the range, project the main run.

The pilot has exactly three uses (preregistration §6.2): prove the pipeline runs
end to end, measure seconds per item and peak memory, and check that pi falls in
0.10-0.40. It does not resize the study: if pi lands outside the range, the power
table of §6.1 is extended, and alpha and the target power are untouched.

Requires:
    python3 src/inference/run.py --task pilot --model_id ... --model_short ...

Output: printed report, results/tables/pilot_pi.csv
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.loader import LANGS, LANG_NAME, available_models, load_main  # noqa: E402

PI_RANGE = (0.10, 0.40)
CHANCE = 0.25  # quatre options ; seuil d'admission du troisième modèle (§12, 2026-12-30)


def pairwise_discordance(data: dict) -> tuple[np.ndarray, list[tuple[str, str]]]:
    pairs = list(itertools.combinations(LANGS, 2))
    matrix = np.zeros((data["n_items"], len(pairs)))
    for k, (a, b) in enumerate(pairs):
        matrix[:, k] = (data[a]["correct"] != data[b]["correct"]).astype(float)
    return matrix, pairs


def cluster_bootstrap(matrix: np.ndarray, link: np.ndarray, n_boot: int = 5000,
                      seed: int = 0) -> tuple[float, float, float]:
    """pi is the mean over pairs; items are resampled, pairs are not independent."""
    uniq = np.unique(link)
    idx = {c: np.where(link == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    est = float(matrix.mean())
    draws = np.array([
        matrix[np.concatenate([idx[c] for c in rng.choice(uniq, len(uniq), replace=True)])].mean()
        for _ in range(n_boot)])
    return est, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main() -> None:
    models = available_models("pilot")
    if not models:
        print("aucun résultat de pilote : lancer --task pilot d'abord")
        return

    rows = []
    for model in models:
        data = load_main(model, langs=LANGS, task="pilot")
        matrix, pairs = pairwise_discordance(data)
        est, lo, hi = cluster_bootstrap(matrix, data["link"])

        print(f"\n{model} — {data['n_items']} items, {len(pairs)} paires de langues")
        for k, (a, b) in enumerate(pairs):
            print(f"  {LANG_NAME[a]:>9} / {LANG_NAME[b]:<9} {matrix[:, k].mean():.3f}")
        inside = PI_RANGE[0] <= est <= PI_RANGE[1]
        print(f"  pi = {est:.3f}  IC95 [{lo:.3f} ; {hi:.3f}]  "
              f"{'dans' if inside else 'HORS'} la plage {PI_RANGE}")

        correct = np.stack([data[l]["correct"] for l in LANGS], axis=1).astype(float)
        acc, alo, ahi = cluster_bootstrap(correct, data["link"])
        print(f"  précision = {acc:.3f}  IC95 [{alo:.3f} ; {ahi:.3f}]  "
              f"{'au-dessus du hasard' if alo > CHANCE else 'NON DISTINGUABLE DU HASARD (0,25)'}")

        timing_path = os.path.join(ROOT, "results", "logs", f"timing__pilot__{model}.json")
        if os.path.exists(timing_path):
            t = json.load(open(timing_path))
            per_item = t["seconds_per_item"]
            print(f"  {per_item} s/item, {t['peak_memory_gb']} Go de pointe")
            for n in (171, 400):
                print(f"  projection palier A à n={n} : "
                      f"{n * len(LANGS) * per_item / 3600:.1f} h")

        rows.append({"model": model, "n_items": data["n_items"], "pi": round(est, 4),
                     "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                     "inside_range": inside,
                     "accuracy": round(acc, 4), "acc_ci_low": round(alo, 4),
                     "acc_ci_high": round(ahi, 4), "above_chance": alo > CHANCE,
                     "seconds_per_item": (json.load(open(timing_path))["seconds_per_item"]
                                          if os.path.exists(timing_path) else "")})

    out_dir = os.path.join(ROOT, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "pilot_pi.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nécrit {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
