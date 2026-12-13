"""Split LINGUAFIDE-QA into a pilot set and a main set, deterministically.

The pilot estimates the discordance rate pi used by the power analysis. The pilot
items are then excluded from every primary analysis, so that the rate used to size
the study is not estimated on the same data that tests it.

Usage:
    python3 scripts/make_pilot_split.py            # writes data/metadata/pilot_split.json
    python3 scripts/make_pilot_split.py --dry-run  # prints only
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
OUT = os.path.join(ROOT, "data", "metadata", "pilot_split.json")
SEED = 20270105
N_PILOT = 50


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-pilot", type=int, default=N_PILOT)
    args = ap.parse_args()

    ids = sorted({json.loads(l)["item_id"] for l in open(BENCH, encoding="utf-8")})
    rng = np.random.default_rng(SEED)
    pilot = sorted(rng.choice(ids, size=min(args.n_pilot, len(ids)), replace=False).tolist())
    main_ids = [i for i in ids if i not in set(pilot)]

    print(f"items: {len(ids)} | pilote: {len(pilot)} | analyse principale: {len(main_ids)}")
    if args.dry_run:
        return
    payload = {
        "seed": SEED,
        "n_pilot": len(pilot),
        "n_main": len(main_ids),
        "purpose": "le pilote sert a estimer le taux de discordance pi ; il est exclu "
                   "de toutes les analyses primaires",
        "pilot_item_ids": pilot,
        "main_item_ids": main_ids,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"écrit {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
