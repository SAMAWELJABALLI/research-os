"""Contrôles de santé d'un run, sans aucune métrique de performance.

Vérifie la plomberie : lignes par cellule, doublons, probabilités qui somment à 1,
valeurs finies, masse des options, cinq options partout, et surtout que les prompts
de A, B et C diffèrent bien pour chaque item — sans quoi la condition C ne serait
qu'une copie de A et le contrôle de longueur serait vide.

    python3 scripts/check_step1.py results/raw/evidence__qwen25-0.5b.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import math

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]
CONDS = ["A", "B", "C"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--expect-options", type=int, default=5)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    cells = collections.Counter((r["language"], r["condition"]) for r in rows)
    print(f"{len(rows)} lignes, {len({(r['item_id'], r['language'], r['condition']) for r in rows})} clés")
    print(f"{'langue':10} {'cond':5} {'lignes':>6} {'items':>5} {'Σp ok':>6} "
          f"{'finies':>6} {'masse min':>9} {'n_opts':>6}")

    problems = []
    for lang in LANGS:
        for cond in CONDS:
            sub = [r for r in rows if r["language"] == lang and r["condition"] == cond]
            if not sub:
                continue
            items = {r["item_id"] for r in sub}
            dup = len(sub) - len(items)
            if dup:
                problems.append(f"{lang}/{cond} : {dup} doublon(s)")
            bad_sum = sum(1 for r in sub if abs(sum(r["probs"]) - 1.0) > 1e-6)
            non_finite = sum(1 for r in sub
                             if not all(math.isfinite(x) for x in r["probs"]))
            if bad_sum:
                problems.append(f"{lang}/{cond} : {bad_sum} somme(s) de probs hors 1")
            if non_finite:
                problems.append(f"{lang}/{cond} : {non_finite} valeur(s) non finie(s)")
            opts = {r["n_options"] for r in sub}
            if opts != {args.expect_options}:
                problems.append(f"{lang}/{cond} : n_options={sorted(opts)}")
            mass = min(r["letter_mass"] for r in sub)
            print(f"{lang:10} {cond:5} {len(sub):6} {len(items):5} "
                  f"{len(sub) - bad_sum:6} {len(sub) - non_finite:6} "
                  f"{mass:9.3f} {sorted(opts)[0]:6}")

    # Un prompt différent par item et par condition, et A, B, C distincts.
    shas = collections.defaultdict(dict)
    for r in rows:
        shas[(r["item_id"], r["language"])][r["condition"]] = r["prompt_sha256"]
    same_ab = sum(1 for d in shas.values() if d.get("A") == d.get("B"))
    same_ac = sum(1 for d in shas.values() if d.get("A") == d.get("C"))
    same_bc = sum(1 for d in shas.values() if d.get("B") == d.get("C"))
    print(f"\nprompts identiques : A=B {same_ab}, A=C {same_ac}, B=C {same_bc} "
          f"sur {len(shas)} couples (item, langue)")
    if same_ab or same_ac or same_bc:
        problems.append(f"prompts identiques A=B {same_ab}, A=C {same_ac}, B=C {same_bc}")

    gold = sum(1 for r in rows if not 0 <= r["gold_index"] < r["n_options"])
    if gold:
        problems.append(f"{gold} gold_index hors des options")

    print("\n" + ("aucun problème" if not problems else "\n".join(problems)))


if __name__ == "__main__":
    main()
