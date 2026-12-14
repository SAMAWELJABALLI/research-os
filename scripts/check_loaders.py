"""Read-only check: can E1 to E7 load what is in results/raw?

Counts rows, languages and conditions, and checks the integrity of the arrays.
Prints no metric: this is a plumbing check, not a result.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.metrics.loader import (LANGS, available_models, load_evidence,  # noqa: E402
                                load_main)

TASKS = {"main": (load_main, "E1, E2, E3, E5, E6, E7"),
         "evidence": (load_evidence, "E4, E6 (partie preuve)")}


def check(task: str, models: list[str]) -> int:
    loader, who = TASKS[task]
    print(f"\n=== tâche {task} — utilisée par {who} ===")
    if not models:
        print("  aucun fichier brut : rien à charger")
        return 0
    bad = 0
    for m in models:
        try:
            d = loader(m)
        except Exception as exc:
            print(f"  {m:16} ÉCHEC : {type(exc).__name__}: {exc}")
            bad += 1
            continue
        if task == "main":
            cells = {lang: d[lang] for lang in d["langs"]}
            conds = "A"
        else:
            cells = {(lang, c): d[(lang, c)] for lang in d["langs"] for c in ("A", "B")}
            conds = "A,B"
        counts = {k: len(v["pred"]) for k, v in cells.items()}
        n_items = len(d["item_ids"])
        complete = all(v == n_items for v in counts.values())
        probs_ok = all(bool(np.allclose(v["probs"].sum(axis=1), 1.0, atol=1e-4))
                       for v in cells.values())
        finite = all(bool(np.isfinite(v["probs"]).all() and np.isfinite(v["confidence"]).all())
                     for v in cells.values())
        flag = "" if (complete and probs_ok and finite) else "  <-- À REGARDER"
        if flag:
            bad += 1
        print(f"  {m:16} items={n_items:4} conditions={conds} "
              f"cellules={len(counts)} par cellule={sorted(set(counts.values()))} "
              f"complètes={complete} somme=1:{probs_ok} finies={finite}{flag}")
    return bad


def main() -> None:
    print("fichiers bruts présents :")
    raw = os.path.join(ROOT, "results", "raw")
    files = sorted(os.listdir(raw)) if os.path.isdir(raw) else []
    for f in files:
        print(f"  {f:40} {os.path.getsize(os.path.join(raw, f))/1024:8.1f} Ko")
    if not files:
        print("  (aucun)")

    bad = 0
    for task in TASKS:
        bad += check(task, available_models(task))
    print("\nLEDGER :", end=" ")
    led = os.path.join(ROOT, "LEDGER.jsonl")
    if os.path.exists(led):
        rows = [json.loads(x) for x in open(led, encoding="utf-8") if x.strip()]
        print(f"{len(rows)} entrées, statuts={sorted({r['status'] for r in rows})}")
    else:
        print("absent")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
