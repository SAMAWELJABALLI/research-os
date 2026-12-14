"""Tire le sous-ensemble secondaire, une fois, avant tout run.

Cinquante items parmi les 171 retenus, graine fixe, items parallèles : les cinq
langues portent le même item_id, donc 50 items donnent 50 lignes par langue. La
liste est écrite dans data/metadata/secondary_subset.json et recopiée au §12 du
pré-enregistrement ; le tirage n'est jamais refait ensuite.

    python3 data/make_secondary_subset.py            # écrit le fichier
    python3 data/make_secondary_subset.py --check    # vérifie qu'il n'a pas bougé
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
OUT = os.path.join(ROOT, "data", "metadata", "secondary_subset.json")

N_ITEMS = 50
SEED = 20261213
CREATED = "2026-12-14"
# Item du jeu pilote (hors benchmark) servant d'exemple few-shot pour la tâche
# verbalisée. Il est retiré du test de format pour ne pas mesurer un exemple.
FEWSHOT_ITEM = "bblp-0010"


def item_ids() -> list[str]:
    ids = set()
    for line in open(BENCH, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r["condition"] == "A":
                ids.add(r["item_id"])
    return sorted(ids)


def draw() -> dict:
    ids = item_ids()
    chosen = sorted(random.Random(SEED).sample(ids, N_ITEMS))
    payload = {
        "name": "secondary",
        "n_items": N_ITEMS,
        "n_per_language": N_ITEMS,
        "parallel": True,
        "seed": SEED,
        "source": "data/linguafide_qa/linguafide_qa.jsonl, condition A",
        "population": len(ids),
        "created": CREATED,
        "item_ids": chosen,
        "fewshot_item": FEWSHOT_ITEM,
        "fewshot_excluded_from_format_test": True,
    }
    payload["sha256"] = hashlib.sha256(
        ",".join(chosen).encode()).hexdigest()
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="ne réécrit rien : vérifie que le fichier correspond au tirage")
    args = ap.parse_args()

    payload = draw()
    if args.check:
        if not os.path.exists(OUT):
            raise SystemExit(f"absent : {OUT}")
        on_disk = json.load(open(OUT, encoding="utf-8"))
        same = on_disk["item_ids"] == payload["item_ids"] and on_disk["seed"] == payload["seed"]
        print(f"{'identique' if same else 'DIFFÉRENT'} : {len(on_disk['item_ids'])} items, "
              f"graine {on_disk['seed']}, sha256 {on_disk['sha256'][:16]}")
        raise SystemExit(0 if same else 1)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"écrit {OUT} : {len(payload['item_ids'])} items, graine {SEED}, "
          f"sha256 {payload['sha256'][:16]}")
    print("premiers ids :", ", ".join(payload["item_ids"][:5]))


if __name__ == "__main__":
    main()
