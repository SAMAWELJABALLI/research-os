"""Taux d'échec de format de la tâche verbalisée, par langue et par modèle.

Mesuré sur les items du pilote, hors benchmark, exemple few-shot exclu (§12.3.3). Ce
n'est pas un diagnostic interne : le taux est rapporté comme un résultat, et il
conditionne l'usage de la confiance verbalisée comme signal secondaire.

    python3 experiments/E6_ablation/format_failure.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.extraction import read_jsonl  # noqa: E402
from src.metrics.loader import LANGS, LANG_NAME  # noqa: E402

COLUMNS = ["model", "language", "language_name", "n", "letter_found",
           "confidence_found", "format_ok", "failure_rate", "ambiguous",
           "patterns"]


def run(raw_dir: str, out_csv: str, suffix: str = "pilotvb") -> list[dict]:
    files = [f for f in sorted(os.listdir(raw_dir))
             if f.startswith("verbalized__") and f.endswith(f"-{suffix}.jsonl")]
    rows = []
    for f in files:
        model = f[len("verbalized__"):-len(f"-{suffix}.jsonl")]
        data = read_jsonl(os.path.join(raw_dir, f))
        for lang in LANGS:
            sub = [r for r in data if r["language"] == lang]
            if not sub:
                continue
            n = len(sub)
            letter = sum(r.get("pred_index", -1) >= 0 for r in sub)
            conf = sum(r.get("confidence") is not None for r in sub)
            ok = sum(bool(r.get("parse_ok")) for r in sub)
            patterns = collections.Counter(r.get("pattern") or "aucun" for r in sub)
            rows.append({
                "model": model, "language": lang, "language_name": LANG_NAME[lang],
                "n": n, "letter_found": letter, "confidence_found": conf,
                "format_ok": ok, "failure_rate": round(1 - ok / n, 3),
                "ambiguous": sum(bool(r.get("ambiguous")) for r in sub),
                "patterns": json.dumps(dict(patterns), ensure_ascii=False),
            })
    if rows:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w", encoding="utf-8") as f:
            f.write(",".join(COLUMNS) + "\n")
            for r in rows:
                f.write(",".join(str(r[k]) for k in COLUMNS) + "\n")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "results", "raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables",
                                                  "format_failure.csv"))
    ap.add_argument("--suffix", default="pilotvb")
    args = ap.parse_args()
    rows = run(args.raw, args.out, args.suffix)
    if not rows:
        print(f"aucun verbalized__*-{args.suffix}.jsonl : rien à mesurer")
        return
    for r in rows:
        print(f"{r['model']:22} {r['language_name']:8} n={r['n']:3} "
              f"lettre={r['letter_found']:3} conf={r['confidence_found']:3} "
              f"échec={r['failure_rate']:.0%} ambigu={r['ambiguous']}")


if __name__ == "__main__":
    main()
