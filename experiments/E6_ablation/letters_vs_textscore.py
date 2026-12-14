"""Lettres vs vraisemblance de l'option complète (contrôle de validité).

Les deux signaux portent sur les mêmes items (tâche main, condition A) : le signal
« lettres » vient de main__<modèle>.jsonl, le signal « texte » de
textscore__<modèle>.jsonl, produit sur le même prompt. Écrit les lignes
`letter_vs_textscore` de results/tables/table8_ablation.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.extraction import (pair, read_jsonl, summarise,  # noqa: E402
                                    write_rows)
from src.metrics.loader import LANGS  # noqa: E402

def models_in(raw_dir: str, prefix: str) -> list[str]:
    return [f[len(prefix):-6] for f in sorted(os.listdir(raw_dir))
            if f.startswith(prefix) and f.endswith(".jsonl")]


COMPARISON = "letter_vs_textscore"


def run(raw_dir: str, out_csv: str) -> list[dict]:
    rows = []
    for model in models_in(raw_dir, "textscore__"):
        letter_path = os.path.join(raw_dir, f"main__{model}.jsonl")
        other_path = os.path.join(raw_dir, f"textscore__{model}.jsonl")
        if not (os.path.exists(letter_path) and os.path.exists(other_path)):
            continue
        letter_rows, other_rows = read_jsonl(letter_path), read_jsonl(other_path)
        for lang in LANGS:
            pairs = [p for p in pair(letter_rows, other_rows, condition="A")
                     if p["language"] == lang]
            n_total = sum(1 for r in other_rows
                          if r["language"] == lang and r.get("condition") == "A")
            if n_total == 0:
                continue
            rows.append({"model": model, "language": lang,
                         **summarise(pairs, n_total)})
    if rows:
        write_rows(out_csv, rows, COMPARISON)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "results", "raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables",
                                                  "table8_ablation.csv"))
    args = ap.parse_args()
    rows = run(args.raw, args.out)
    if not rows:
        print("aucun couple main__/textscore__ : rien à comparer")
        return
    for r in rows:
        print(f"{r['model']:16} {r['language']:9} n={r['n']:4}/{r['n_total']:4} "
              f"accord={r['spearman']:.2f} (acc, ece, auroc des deux signaux écrits "
              f"dans {os.path.basename(args.out)})")


if __name__ == "__main__":
    main()
