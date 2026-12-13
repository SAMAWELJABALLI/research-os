"""Tests for the metric implementations and the data invariants.

Run with: python3 -m pytest tests -q
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.calibration.temperature import (apply_temperature, fit_temperature)  # noqa: E402
from src.metrics.calibration import (aurc_from_scores, brier_toplabel, ece,  # noqa: E402
                                     risk_at_coverage)
from src.metrics.consistency import centred_logit, clcd_item  # noqa: E402
from src.metrics.loader import LANGS, margin  # noqa: E402


def test_ece_perfectly_calibrated_is_zero():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 200_000)
    correct = (rng.uniform(0, 1, 200_000) < conf).astype(float)
    assert ece(conf, correct, 15) < 0.01


def test_ece_detects_overconfidence():
    conf = np.full(1000, 0.9)
    correct = (np.arange(1000) % 2).astype(float)
    assert abs(ece(conf, correct, 15) - 0.4) < 1e-9


def test_brier_bounds():
    assert brier_toplabel(np.array([1.0, 0.0]), np.array([1.0, 1.0])) == 0.5
    assert brier_toplabel(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0


def test_aurc_orders_correctly():
    correct = np.array([1, 1, 1, 0, 0, 0], float)
    good = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])   # perfectly ranked
    bad = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])    # inverted
    assert aurc_from_scores(good, correct) < aurc_from_scores(bad, correct)
    assert risk_at_coverage(good, correct, 0.5) == 0.0
    assert risk_at_coverage(bad, correct, 0.5) == 1.0


def test_monotone_invariance_of_risk_coverage():
    """Proposition 1: a strictly increasing map cannot change the curve."""
    rng = np.random.default_rng(1)
    s = rng.normal(size=500)
    y = (rng.uniform(size=500) < 0.6).astype(float)
    for phi in [lambda x: np.exp(x), lambda x: 3 * x + 1, lambda x: x ** 3]:
        for cov in [0.2, 0.5, 0.8]:
            assert np.isclose(risk_at_coverage(s, y, cov),
                              risk_at_coverage(phi(s), y, cov))
        assert np.isclose(aurc_from_scores(s, y), aurc_from_scores(phi(s), y))


def test_temperature_scaling_is_monotone_in_margin():
    """Margin after scaling is the original margin divided by T."""
    z = np.array([[3.0, 1.0, 0.0, -1.0], [0.5, 0.4, 0.3, 0.2]])
    for T in [0.5, 1.0, 2.0]:
        p = apply_temperature(z, T)
        m = margin(np.log(np.clip(p, 1e-12, 1)))
        assert np.allclose(m, margin(z) / T, rtol=1e-6)


def test_fit_temperature_recovers_scale():
    rng = np.random.default_rng(2)
    n, k = 4000, 4
    z = rng.normal(size=(n, k))
    gold = rng.integers(0, k, n)
    # Sharp logits are overconfident; the fitted temperature should exceed 1.
    T = fit_temperature(3.0 * z, gold)
    assert T > 1.0


def test_clcd_properties():
    assert clcd_item(np.array([0.5, 0.5, 0.5])) == 0.0
    assert np.isclose(clcd_item(np.array([0.0, 1.0])), 1.0)
    a = np.array([0.2, 0.9, 0.4])
    assert np.isclose(clcd_item(a), clcd_item(a[::-1]))


def test_centred_logit_is_monotone():
    p = np.linspace(0.01, 0.99, 50)
    cl = np.array([centred_logit(np.array([x, (1 - x) / 3, (1 - x) / 3, (1 - x) / 3]))[0]
                   for x in p])
    assert np.all(np.diff(cl) > 0)


def test_belebele_alignment_invariants():
    path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    if not os.path.exists(path):
        return
    items = [json.loads(l) for l in open(path, encoding="utf-8")]
    assert len(items) > 100
    ids = [it["item_id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate item ids"
    for it in items[:50]:
        for lang in LANGS:
            L = it["langs"][lang]
            assert len(L["options"]) == 4
            assert 0 <= it["gold_index"] < 4
            assert L["options"][it["gold_index"]] == L["gold_text"]


def test_linguafide_qa_crossed_design():
    path = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
    if not os.path.exists(path):
        return
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    keys = {(r["item_id"], r["language"], r["condition"]) for r in recs}
    assert len(keys) == len(recs), "duplicate records"
    items = {r["item_id"] for r in recs}
    for i in items:
        for lang in LANGS:
            for cond in ("A", "B", "C"):
                assert (i, lang, cond) in keys, (i, lang, cond)
    by_key = {(r["item_id"], r["language"], r["condition"]): r for r in recs}
    for r in recs:
        if r["condition"] == "B":
            # The abstention option is appended by the prompt and is not stored in
            # `options`; gold_index still points at the now-unsupported gold option.
            assert 0 <= r["gold_index"] < 4
            assert len(r["options"]) == 4
            a = by_key[(r["item_id"], r["language"], "A")]
            assert r["gold_index"] == a["gold_index"]


def test_validation_report_matches_data():
    vpath = os.path.join(ROOT, "data", "metadata", "linguafide_qa_validation.json")
    dpath = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
    if not (os.path.exists(vpath) and os.path.exists(dpath)):
        return
    rep = json.load(open(vpath, encoding="utf-8"))
    recs = [json.loads(l) for l in open(dpath, encoding="utf-8")]
    no_removal = {(r["item_id"], r["language"]) for r in recs
                  if r["condition"] == "A" and not r["evidence_sentences"]}
    assert rep["n_invalid_pairs"] == len(no_removal)
    assert {tuple(x) for x in rep["invalid_pairs"]} == no_removal


def test_one_item_per_passage():
    """Belebele has 900 questions over 488 passages, so clustering is possible in
    general. LINGUAFIDE-QA keeps one item per passage; if that ever changes, the
    bootstrap unit must change with it, so the invariant is asserted here."""
    path = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
    if not os.path.exists(path):
        return
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    links = {r["item_id"]: r["link"] for r in recs}
    assert len(links) == len({v for v in links.values()}), "plusieurs items par passage"


def test_cluster_bootstrap_widens_ci():
    """Two observations per cluster, perfectly correlated within cluster: the
    cluster bootstrap must give a wider interval than the item-level one."""
    import numpy as np

    from src.statistics.inference import cluster_bootstrap_ci

    rng = np.random.default_rng(0)
    n_clusters = 80
    cluster_vals = rng.integers(0, 2, n_clusters).astype(float)
    values = np.repeat(cluster_vals, 2)
    clusters = np.repeat(np.arange(n_clusters), 2)

    item = cluster_bootstrap_ci(values, np.arange(len(values)), n_boot=2000, seed=1)
    clus = cluster_bootstrap_ci(values, clusters, n_boot=2000, seed=1)
    assert item["estimate"] == clus["estimate"]
    assert (clus["ci_high"] - clus["ci_low"]) > (item["ci_high"] - item["ci_low"])


def test_pilot_disjoint_from_benchmark():
    """Le pilote qui estime pi est tiré hors des 171 items : aucun passage commun."""
    pilot_path = os.path.join(ROOT, "data", "pilot", "pilot.jsonl")
    bench_path = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
    if not (os.path.exists(pilot_path) and os.path.exists(bench_path)):
        return
    pilot = {json.loads(l)["link"] for l in open(pilot_path, encoding="utf-8")}
    bench = {json.loads(l)["link"] for l in open(bench_path, encoding="utf-8")}
    assert pilot and not (pilot & bench)


def test_two_sample_bootstrap_detects_separation():
    """Groupes indépendants : la différence doit être estimée sans biais et
    l'intervalle doit exclure zéro quand la séparation est nette."""
    import numpy as np

    from src.statistics.inference import two_sample_bootstrap_ci

    rng = np.random.default_rng(0)
    a = rng.binomial(1, 0.85, 200).astype(float)
    b = rng.binomial(1, 0.45, 200).astype(float)
    r = two_sample_bootstrap_ci(a, b, n_boot=2000, seed=1)
    assert abs(r["estimate"] - (a.mean() - b.mean())) < 1e-9
    assert r["ci_low"] > 0 and r["p_two_sided"] < 0.01
