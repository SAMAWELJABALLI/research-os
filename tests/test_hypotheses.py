"""Les tests de H1 à H4 sur données synthétiques : ils doivent pouvoir échouer."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments import hypothesis_tests as H  # noqa: E402
from src.statistics.pairwise import signed_pairwise  # noqa: E402

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab"]
N = 171
B = 600


def _data(shift=None, acc=None, seed=0):
    rng = np.random.default_rng(seed)
    out = {"langs": LANGS, "link": np.array([f"p{i}" for i in range(N)], dtype=object)}
    for l in LANGS:
        logits = rng.normal(0, 1, (N, 4))
        out[l] = {"correct": (rng.random(N) < (acc or {}).get(l, 0.9)).astype(float),
                  "confidence": np.clip(0.8 + rng.normal(0, 0.05, N)
                                        + (shift or {}).get(l, 0.0), 0, 1),
                  "letter_logits": logits}
    return out


def _hits(rows):
    return {(r["lang_a"], r["lang_b"]) for r in rows if r["significant"]}


def test_h2_not_supported_when_only_noise_differs():
    # La dispersion absolue est strictement positive ici ; le test signé ne conclut pas.
    d = _data()
    conf = np.stack([d[l]["confidence"] for l in LANGS])
    assert np.abs(conf[0] - conf[1]).mean() > 0.03
    assert _hits(H.test_h2(d, B)) == set()


def test_h2_detects_systematic_shift():
    hits = _hits(H.test_h2(_data(shift={"arb_Arab": -0.1}), B))
    assert hits == {("eng_Latn", "arb_Arab"), ("fra_Latn", "arb_Arab")}


def test_h2_uses_only_items_correct_everywhere():
    d = _data()
    expected = int(np.all([d[l]["correct"] == 1 for l in LANGS], axis=0).sum())
    assert {r["n"] for r in H.test_h2(d, 50)} == {expected}


def test_h3_null_and_effect_at_registered_coverage():
    assert H.PRIMARY_COVERAGE == 0.80
    assert _hits(H.test_h3(_data(), B)) == set()
    hits = _hits(H.test_h3(_data(acc={"arb_Arab": 0.5}), B))
    assert ("eng_Latn", "arb_Arab") in hits and ("eng_Latn", "fra_Latn") not in hits


def test_h4_drops_ineffective_items_in_every_language():
    rng = np.random.default_rng(1)
    ids = [f"i{i}" for i in range(N)]
    d = {"langs": LANGS}
    for l, p in zip(LANGS, (0.1, 0.1, 0.5)):
        d[(l, "B")] = {"item_ids": ids, "abstained": rng.random(N) < p,
                       "link": np.array(ids, dtype=object)}
    rows = H.test_h4(d, {("i3", "arb_Arab"), ("i4", "eng_Latn")}, B)
    assert {r["n"] for r in rows} == {N - 2}
    assert _hits(rows) >= {("eng_Latn", "arb_Arab"), ("fra_Latn", "arb_Arab")}


def test_family_false_positive_rate_is_controlled():
    # Sans aucun effet, au plus ~5 % des études doivent conclure (40 études simulées ;
    # plus de 6 fausses alertes a une probabilité inférieure à 1 % si le taux est 5 %).
    ids = np.array([f"i{i}" for i in range(N)], dtype=object)
    hits = {"H2": 0, "H3": 0, "H4": 0}
    for seed in range(40):
        d = _data(seed=seed)
        rng = np.random.default_rng(1000 + seed)
        for l in LANGS:
            d[(l, "B")] = {"item_ids": list(ids), "abstained": rng.random(N) < 0.1, "link": ids}
        hits["H2"] += bool(_hits(H.test_h2(d, 200)))
        hits["H3"] += bool(_hits(H.test_h3(d, 200)))
        hits["H4"] += bool(_hits(H.test_h4(d, set(), 200)))
    assert max(hits.values()) <= 6, hits


def test_bootstrap_p_is_never_zero():
    x = {"a": np.ones(50), "b": np.zeros(50)}
    r = signed_pairwise(lambda l, i: float(x[l][i].mean()), ["a", "b"], np.arange(50), 200)[0]
    assert r["p"] > 0 and r["diff"] == 1.0
