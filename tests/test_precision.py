"""The adoption test of §12.1 must reject what it claims to reject.

These tests use synthetic runs, no model: what is under test is the decision
procedure, not the engine. Each case isolates one failure mode, so a bug in one
quantity cannot be masked by the others.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics.precision import (CONF_TOL, FLIPS_TOL, precision_report,
                                   summary_line)

LANGS = ["eng_Latn", "fra_Latn"]
N = 60
BOOT = 300


def _probs(conf: float, at: int = 0, n_opts: int = 4) -> list[float]:
    """Confidence at the requested option, the rest spread evenly."""
    rest = (1.0 - conf) / (n_opts - 1)
    out = [rest] * n_opts
    out[at] = conf
    return out


def _run(confs: dict[str, np.ndarray], preds: dict[str, np.ndarray] | None = None,
         gold: np.ndarray | None = None) -> dict:
    gold = np.arange(N) % 4 if gold is None else gold
    by_lang = {}
    for lang, c in confs.items():
        preds_l = preds[lang] if preds else gold
        by_lang[lang] = [{"probs": _probs(float(c[i]), int(preds_l[i])),
                          "gold_index": int(gold[i])} for i in range(N)]
    return {"by_lang": by_lang}


def _report(ref, cand):
    return precision_report(ref, cand, LANGS, n_boot=BOOT)


def test_identical_runs_are_adopted():
    conf = {l: np.full(N, 0.7) for l in LANGS}
    rep = _report(_run(conf), _run(conf))
    assert rep["adopted"], rep["failures"]
    assert rep["failures"] == []
    assert abs(rep["conf"]["eng_Latn"]["estimate"]) < 1e-12


def test_small_noise_is_adopted():
    rng = np.random.default_rng(1)
    conf = {l: np.clip(0.6 + rng.normal(0, 0.1, N), 0.05, 0.95) for l in LANGS}
    noisy = {l: np.clip(conf[l] + rng.normal(0, 0.002, N), 0.05, 0.95) for l in LANGS}
    rep = _report(_run(conf), _run(noisy))
    assert rep["adopted"], rep["failures"]


def test_uniform_bias_in_one_language_is_rejected():
    conf = {l: np.full(N, 0.7) for l in LANGS}
    shifted = {l: conf[l].copy() for l in LANGS}
    shifted["eng_Latn"] = conf["eng_Latn"] + 0.02
    rep = _report(_run(conf), _run(shifted))
    assert not rep["adopted"]
    kinds = {f["quantity"] for f in rep["failures"]}
    assert "conf" in kinds
    assert any(f["where"] == "eng_Latn" for f in rep["failures"])


def test_differential_bias_between_languages_is_rejected():
    """The quantity that could fabricate a cross-lingual gap, isolated."""
    conf = {l: np.full(N, 0.7) for l in LANGS}
    shifted = {"eng_Latn": conf["eng_Latn"] + 0.008,
               "fra_Latn": conf["fra_Latn"] - 0.008}
    rep = _report(_run(conf), _run(shifted))
    assert not rep["adopted"]
    bias_fail = [f for f in rep["failures"] if f["quantity"] == "bias_pair"]
    assert bias_fail, rep["failures"]
    assert abs(rep["bias_pair"]["eng_Latn|fra_Latn"]["estimate"] - 0.016) < 1e-9


def test_bf16_scale_noise_is_rejected():
    rng = np.random.default_rng(2)
    conf = {l: np.clip(0.6 + rng.normal(0, 0.1, N), 0.05, 0.95) for l in LANGS}
    noisy = {l: np.clip(conf[l] + rng.normal(0, 0.03, N), 0.05, 0.95) for l in LANGS}
    rep = _report(_run(conf), _run(noisy))
    assert not rep["adopted"]
    assert any(f["quantity"] in ("conf", "brier") for f in rep["failures"])


def test_answer_flips_are_rejected_even_with_stable_confidence():
    conf = {l: np.full(N, 0.6) for l in LANGS}
    gold = np.arange(N) % 4
    flipped = gold.copy()
    flipped[:5] = (flipped[:5] + 1) % 4  # 5 items sur 60 = 8,3 %
    preds = {"eng_Latn": flipped, "fra_Latn": gold}
    rep = _report(_run(conf, gold=gold), _run(conf, preds=preds, gold=gold))
    assert not rep["adopted"]
    assert any(f["quantity"] == "flips" for f in rep["failures"])


def test_ece_is_reported_but_decides_nothing():
    conf = {l: np.linspace(0.5, 0.95, N) for l in LANGS}
    shifted = {l: np.clip(conf[l] + 0.001, 0, 1) for l in LANGS}
    rep = _report(_run(conf), _run(shifted))
    assert set(rep["ece_ref"]) == set(LANGS)
    assert rep["ece_pair_gap"]
    assert rep["adopted"]
    assert all(f["quantity"] != "ece" for f in rep["failures"])


def test_thresholds_are_the_registered_ones():
    assert CONF_TOL == 0.005
    assert FLIPS_TOL == 0.02
    rng = np.random.default_rng(3)
    conf = {l: np.clip(0.6 + rng.normal(0, 0.1, N), 0.05, 0.95) for l in LANGS}
    rep = _report(_run(conf), _run(conf))
    assert "conf" in summary_line(rep)
