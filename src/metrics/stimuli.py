"""Audit lexical des stimuli : B et C privent-ils vraiment le passage de la preuve ?

Trois propriétés sont mesurées sur le jeu gelé, sans modèle :

- `B_same_as_A` : la transformation n'a rien retiré (réponse d'or sans recouvrement
  lexical avec les phrases, la suppression est vide et la vérification de fuite passe
  parce que la fuite vaut zéro) ;
- `C_same_as_A` : même cas pour la substitution neutre ;
- `C_leak` : part des tokens de la réponse d'or encore présente dans une phrase de C.
  C doit remplacer les phrases porteuses par des phrases neutres ; au-delà de 0,25 la
  preuve n'est plus absente et C ne peut pas servir de contrôle de longueur.

Le seuil 0,25 est celui du constructeur (`construct_linguafide_qa.py`), pas un seuil
choisi après avoir vu les résultats des modèles : il porte sur le texte, pas sur les
prédictions.
"""
from __future__ import annotations

import json
import os

from data.construct_linguafide_qa import best_sentence_support, split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
LEAK_MAX = 0.25


def load_records(path: str = DATA) -> dict[tuple[str, str, str], dict]:
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            recs[(r["item_id"], r["language"], r["condition"])] = r
    return recs


def audit_cells(recs: dict[tuple[str, str, str], dict]) -> list[dict]:
    """Une ligne par (item, langue) : ce que B et C ont réellement changé."""
    rows = []
    for (item, lang, cond) in sorted(recs):
        if cond != "A":
            continue
        a = recs[(item, lang, "A")]
        row = {"item_id": item, "language": lang,
               "n_sent_A": len(split_sentences(a["passage"]))}
        for c in ("B", "C"):
            t = recs.get((item, lang, c))
            if t is None:
                row[f"{c}_present"] = 0
                continue
            sents = split_sentences(t["passage"])
            row[f"{c}_present"] = 1
            row[f"{c}_n_sent"] = len(sents)
            row[f"{c}_len_frac"] = round(len(t["passage"]) / max(1, len(a["passage"])), 3)
            row[f"{c}_leak"] = round(best_sentence_support(a["gold_text"], sents), 3)
            row[f"{c}_same_as_A"] = int(t["passage"] == a["passage"])
        rows.append(row)
    return rows


def ineffective_cells(recs: dict[tuple[str, str, str], dict] | None = None,
                      leak_max: float = LEAK_MAX) -> dict[str, set[tuple[str, str]]]:
    """Cellules (item, langue) où la condition ne fait pas ce qu'elle annonce.

    `B` : aucune phrase retirée. `C` : aucune phrase remplacée, ou preuve encore
    présente au-delà de `leak_max`. Les deux ensembles sont utilisés séparément :
    exclure une cellule de la comparaison A contre C n'oblige pas à l'exclure de
    A contre B.
    """
    recs = load_records() if recs is None else recs
    bad = {"B": set(), "C": set()}
    for r in audit_cells(recs):
        key = (r["item_id"], r["language"])
        if r.get("B_same_as_A") == 1:
            bad["B"].add(key)
        if r.get("C_same_as_A") == 1 or (r.get("C_leak") or 0) > leak_max:
            bad["C"].add(key)
    return bad
