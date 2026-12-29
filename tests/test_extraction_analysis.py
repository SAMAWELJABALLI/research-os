"""Tests des deux comparaisons de signaux et du parseur verbalisé.

Tout tourne sur des données synthétiques : aucun chiffre réel n'est lu, aucune
métrique du benchmark n'apparaît ici.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.E6_ablation import letters_vs_textscore, letters_vs_verbalized  # noqa: E402
from src.inference.scoring import extract_verbalized  # noqa: E402
from src.metrics.extraction import pair, spearman  # noqa: E402

LANGS = ["eng_Latn", "fra_Latn"]


def _row(item, lang, cond, conf, correct, **extra):
    return {"item_id": item, "language": lang, "condition": cond,
            "confidence": conf, "correct": correct, **extra}


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture()
def raw(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    main_rows, text_rows, ev_rows, vb_rows = [], [], [], []
    for i, item in enumerate(["x1", "x2", "x3"]):
        for lang in LANGS:
            c = float(i == 0)
            main_rows.append(_row(item, lang, "A", 0.9 - 0.2 * i, c, probs=[0.1] * 4))
            text_rows.append(_row(item, lang, "A", 0.8 - 0.2 * i, c, text_probs=[0.25] * 4))
            ev_rows.append(_row(item, lang, "A", 0.7 - 0.1 * i, c))
            # un item sur trois échoue au format et ne doit pas être comparé
            vb_rows.append(_row(item, lang, "A", None if i == 2 else 0.6,
                                c, parse_ok=i != 2))
    _write(d / "main__synth.jsonl", main_rows)
    _write(d / "textscore__synth.jsonl", text_rows)
    _write(d / "evidence__synth.jsonl", ev_rows)
    _write(d / "verbalized__synth.jsonl", vb_rows)
    return d


def test_textscore_rows_and_merge(raw, tmp_path):
    out = tmp_path / "table8.csv"
    rows = letters_vs_textscore.run(str(raw), str(out))
    assert len(rows) == 2  # deux langues
    assert all(r["n"] == 3 and r["n_total"] == 3 for r in rows)
    with open(out, newline="") as f:
        written = list(csv.DictReader(f))
    assert {r["comparison"] for r in written} == {"letter_vs_textscore"}
    assert set(written[0]) == {"model", "language", "comparison", "n", "n_total",
                               "acc_letter", "acc_other", "ece_letter", "ece_other",
                               "auroc_letter", "auroc_other", "spearman"}


def test_verbalized_drops_unparsed_and_merges(raw, tmp_path):
    out = tmp_path / "table8.csv"
    letters_vs_textscore.run(str(raw), str(out))
    rows = letters_vs_verbalized.run(str(raw), str(out))
    assert len(rows) == 2
    assert all(r["n"] == 2 and r["n_total"] == 3 for r in rows)
    with open(out, newline="") as f:
        written = list(csv.DictReader(f))
    assert {r["comparison"] for r in written} == {"letter_vs_textscore",
                                                  "letter_vs_verbalized"}
    assert len(written) == 4


def test_pair_requires_same_keys(raw):
    letter = [json.loads(x) for x in open(raw / "evidence__synth.jsonl")]
    other = [json.loads(x) for x in open(raw / "verbalized__synth.jsonl")]
    assert len(pair(letter, other, condition="A", require_parse=True)) == 4
    assert len(pair(letter, other, condition="B")) == 0


def test_spearman_monotone_and_ties():
    import numpy as np
    x = np.array([1.0, 2.0, 2.0, 3.0])
    assert spearman(x, x) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    assert spearman(np.ones(4), x) != spearman(np.ones(4), x)  # NaN, NaN


@pytest.mark.parametrize("text,letter,conf", [
    ("B\nConfidence: 98%", "B", 98),
    ("Answer: C\nConfidence: 70%", "C", 70),
    ("The correct answer is B) Partially cut subtitles.\nConfidence: 55%", "B", 55),
    ("D) Some option\nConfidence: 40%", "D", 40),
    ("I think option E is right. Confidence: 12%", "E", 12),
    ("Human language model", None, None),
    ("Confidence: 98%\n\nthe passage is about B) something", None, 98),
])
def test_parser_explicit_patterns(text, letter, conf):
    got = extract_verbalized(text)
    assert got["letter"] == letter
    assert got["confidence_pct"] == conf


def test_parser_flags_conflict():
    got = extract_verbalized("Answer: A\n\nActually the answer is C. Confidence: 50%")
    assert got["letter"] == "A"
    assert got["ambiguous"] is True
    assert got["letters_seen"] == ["A", "C"]
