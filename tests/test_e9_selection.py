"""The decision run must draw its items where §12.1.1 says it does.

The claim in the pre-registration is precise: 100 items, drawn with a fixed seed
from the 171 retained benchmark items, reproducibly. These tests check that the
code makes that claim true rather than approximately true.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("numpy")
from src.metrics.loader import selection_sets  # noqa: E402

run = pytest.importorskip("experiments.E9_parity.run")

LANGS = ["eng_Latn", "fra_Latn"]


def _ids(items, lang="eng_Latn"):
    return [it["item_id"] for it in items[lang]]


def test_draws_100_retained_items():
    keep = selection_sets()["retained"]
    if not keep:
        pytest.skip("audit de sélection absent")
    items = run.load_items(100, LANGS, "retained")
    ids = _ids(items)
    assert len(ids) == 100
    assert set(ids) <= keep
    assert len(set(ids)) == 100


def test_draw_is_reproducible_and_seeded():
    a = _ids(run.load_items(100, LANGS, "retained", seed=20261213))
    b = _ids(run.load_items(100, LANGS, "retained", seed=20261213))
    c = _ids(run.load_items(100, LANGS, "retained", seed=7))
    assert a == b
    assert a != c


def test_languages_are_aligned_by_item():
    items = run.load_items(20, LANGS, "retained")
    assert _ids(items, "eng_Latn") == _ids(items, "fra_Latn")


def test_excluded_subset_is_respected():
    excluded = selection_sets()["excluded"]
    if not excluded:
        pytest.skip("audit de sélection absent")
    ids = _ids(run.load_items(5, LANGS, "excluded"))
    assert set(ids) <= excluded
