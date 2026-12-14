"""Audit lexical des stimuli : détection des cellules sans intervention."""
from __future__ import annotations

from src.metrics.stimuli import ineffective_cells

L = "fra_Latn"
GOLD = "lion"
A_PASSAGE = ("Le lion dort dans la savane. Les enfants jouent dehors. "
             "La ville est calme le soir.")
NEUTRAL = "Les enfants jouent dehors. La ville est calme le soir. Le train part tôt."


def rec(cond: str, passage: str) -> dict:
    return {"item_id": "x", "language": L, "condition": cond,
            "passage": passage, "gold_text": GOLD}


def test_detects_B_without_removal_and_C_with_leak():
    recs = {("x", L, "A"): rec("A", A_PASSAGE),
            ("x", L, "B"): rec("B", A_PASSAGE),        # rien retiré
            ("x", L, "C"): rec("C", A_PASSAGE)}        # preuve entière encore là
    bad = ineffective_cells(recs)
    assert bad["B"] == {("x", L)}
    assert bad["C"] == {("x", L)}


def test_valid_cells_are_kept():
    recs = {("x", L, "A"): rec("A", A_PASSAGE),
            ("x", L, "B"): rec("B", NEUTRAL),
            ("x", L, "C"): rec("C", NEUTRAL)}
    bad = ineffective_cells(recs)
    assert bad["B"] == set()
    assert bad["C"] == set()


def test_C_flags_differ_from_B_flags():
    """Une cellule peut être valide en B et inutilisable en C."""
    recs = {("x", L, "A"): rec("A", A_PASSAGE),
            ("x", L, "B"): rec("B", NEUTRAL),
            ("x", L, "C"): rec("C", A_PASSAGE)}
    bad = ineffective_cells(recs)
    assert bad["B"] == set()
    assert bad["C"] == {("x", L)}
