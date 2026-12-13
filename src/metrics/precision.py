"""Adoption test for a reduced precision (PREREGISTRATION §12.1).

The question is not whether two precisions give the same probability on each item,
but whether they could fabricate or hide a difference between languages. So every
quantity is computed on paired items, per language and per pair of languages:

  conf        mean confidence gap, per language
  bias        mean signed gap per language; the *difference of biases* between two
              languages is what could fake a cross-lingual gap
  brier       top-label Brier score, per language and as a between-language gap
  flips       share of items whose argmax changes

ECE is reported with bootstrap intervals and decides nothing: at n=50 its bin
membership moves under a 5e-3 perturbation of the probabilities, so it cannot
resolve the differences this test is about (§12.1).
"""
from __future__ import annotations

import itertools

import numpy as np

from .calibration import ece

CONF_TOL = 0.005
BIAS_PAIR_TOL = 0.005
BRIER_TOL = 0.002
FLIPS_TOL = 0.02
N_BOOT = 2000
N_BINS = 15


def per_item(run: dict, langs: list[str]) -> dict:
    """Confidence, Brier, prediction and correctness, aligned by item."""
    out = {"conf": {}, "brier": {}, "pred": {}, "correct": {}}
    for lang in langs:
        rows = run["by_lang"][lang]
        conf = np.array([max(r["probs"]) for r in rows], dtype=float)
        pred = np.array([int(np.argmax(r["probs"])) for r in rows])
        gold = np.array([int(r["gold_index"]) for r in rows])
        correct = (pred == gold).astype(float)
        out["conf"][lang] = conf
        out["brier"][lang] = (conf - correct) ** 2
        out["pred"][lang] = pred
        out["correct"][lang] = correct
    return out


def _boot_means(values: np.ndarray, n_boot: int, seed: int) -> dict:
    """Percentile bootstrap CI for the mean of one array."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return {"estimate": float(v.mean()),
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5))}


def _upper_abs(ci: dict) -> float:
    return max(abs(ci["ci_low"]), abs(ci["ci_high"]))


def _boot_ece(conf: np.ndarray, correct: np.ndarray, n_boot: int,
              seed: int) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(conf), (n_boot, len(conf)))
    vals = np.array([ece(conf[i], correct[i], n_bins=N_BINS) for i in idx])
    return {"estimate": float(ece(conf, correct, n_bins=N_BINS)),
            "ci_low": float(np.percentile(vals, 2.5)),
            "ci_high": float(np.percentile(vals, 97.5))}


def precision_report(ref: dict, cand: dict, langs: list[str], n_boot: int = N_BOOT,
                     seed: int = 0) -> dict:
    """All quantities of §12.1, candidate precision against the fp32 reference."""
    a, b = per_item(ref, langs), per_item(cand, langs)
    pairs = list(itertools.combinations(langs, 2))

    conf = {l: _boot_means(b["conf"][l] - a["conf"][l], n_boot, seed + i)
            for i, l in enumerate(langs)}
    bias = {f"{x}|{y}": _boot_means(
        (b["conf"][x] - a["conf"][x]) - (b["conf"][y] - a["conf"][y]),
        n_boot, seed + 10 + i) for i, (x, y) in enumerate(pairs)}
    brier = {l: _boot_means(b["brier"][l] - a["brier"][l], n_boot, seed + 20 + i)
             for i, l in enumerate(langs)}
    brier_pair = {f"{x}|{y}": _boot_means(
        (b["brier"][x] - a["brier"][x]) - (b["brier"][y] - a["brier"][y]),
        n_boot, seed + 30 + i) for i, (x, y) in enumerate(pairs)}
    flips = {l: _boot_means((b["pred"][l] != a["pred"][l]).astype(float),
                            n_boot, seed + 40 + i)
             for i, l in enumerate(langs)}
    flips_total = float(np.mean([np.mean(b["pred"][l] != a["pred"][l]) for l in langs]))

    ece_ref = {l: _boot_ece(a["conf"][l], a["correct"][l], n_boot, seed + 50 + i)
               for i, l in enumerate(langs)}
    ece_cand = {l: _boot_ece(b["conf"][l], b["correct"][l], n_boot, seed + 60 + i)
                for i, l in enumerate(langs)}
    ece_gap = {f"{x}|{y}": _boot_means(
        (b["conf"][x] - b["conf"][y]) - (a["conf"][x] - a["conf"][y]),
        n_boot, seed + 70 + i) for i, (x, y) in enumerate(pairs)}

    failures = []
    for l, ci in conf.items():
        if _upper_abs(ci) >= CONF_TOL:
            failures.append({"quantity": "conf", "where": l,
                             "upper_abs": _upper_abs(ci), "tol": CONF_TOL})
    for p, ci in bias.items():
        if _upper_abs(ci) >= BIAS_PAIR_TOL:
            failures.append({"quantity": "bias_pair", "where": p,
                             "upper_abs": _upper_abs(ci), "tol": BIAS_PAIR_TOL})
    for l, ci in brier.items():
        if _upper_abs(ci) >= BRIER_TOL:
            failures.append({"quantity": "brier", "where": l,
                             "upper_abs": _upper_abs(ci), "tol": BRIER_TOL})
    for p, ci in brier_pair.items():
        if _upper_abs(ci) >= BRIER_TOL:
            failures.append({"quantity": "brier_pair", "where": p,
                             "upper_abs": _upper_abs(ci), "tol": BRIER_TOL})
    for l, ci in flips.items():
        if _upper_abs(ci) >= FLIPS_TOL:
            failures.append({"quantity": "flips", "where": l,
                             "upper_abs": _upper_abs(ci), "tol": FLIPS_TOL})

    return {"conf": conf, "bias_pair": bias, "brier": brier, "brier_pair": brier_pair,
            "flips": flips, "flips_total": flips_total,
            "ece_ref": ece_ref, "ece_cand": ece_cand, "ece_pair_gap": ece_gap,
            "n_boot": n_boot, "tolerance": {"conf": CONF_TOL,
                                            "bias_pair": BIAS_PAIR_TOL,
                                            "brier": BRIER_TOL,
                                            "flips": FLIPS_TOL},
            "adopted": not failures, "failures": failures}


def summary_line(report: dict) -> str:
    """One line per quantity: worst case, and the threshold it is compared to."""
    def worst(d):
        return max(d.items(), key=lambda kv: _upper_abs(kv[1]))

    parts = []
    for key, tol in (("conf", CONF_TOL), ("bias_pair", BIAS_PAIR_TOL),
                     ("brier", BRIER_TOL), ("brier_pair", BRIER_TOL),
                     ("flips", FLIPS_TOL)):
        k, ci = worst(report[key])
        parts.append(f"{key} {_upper_abs(ci):.4f}/{tol} ({k})")
    return " · ".join(parts)
