"""Loading and aligning inference outputs.

All analyses are paired by item_id, so every function returns arrays that share a
common item ordering across languages.
"""
from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "results", "raw")
BENCH = os.path.join(ROOT, "data", "linguafide_qa", "linguafide_qa.jsonl")
PILOT_SPLIT = os.path.join(ROOT, "data", "metadata", "pilot_split.json")
# Le pilote sert à estimer le taux de discordance pi. Il est exclu des analyses
# primaires (pré-enregistrement §6.2). BENCH_INCLUDE_PILOT=1 le réintègre, ce qui ne
# doit servir qu'à l'analyse du pilote lui-même.
INCLUDE_PILOT = os.environ.get("BENCH_INCLUDE_PILOT") == "1"
LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]
# Language-subset ablation without editing code, e.g.
#   BENCH_LANGS=eng_Latn,fra_Latn python3 experiments/E1_calibration/run.py
if os.environ.get("BENCH_LANGS"):
    LANGS = [x for x in os.environ["BENCH_LANGS"].split(",") if x]
LANG_NAME = {"eng_Latn": "English", "fra_Latn": "French", "arb_Arab": "Arabic",
             "spa_Latn": "Spanish", "hin_Deva": "Hindi"}


def main_item_ids() -> set[str] | None:
    """Item ids de l'analyse principale, ou None si le partage n'existe pas encore."""
    if INCLUDE_PILOT or not os.path.exists(PILOT_SPLIT):
        return None
    with open(PILOT_SPLIT, encoding="utf-8") as f:
        return set(json.load(f)["main_item_ids"])


def _links() -> dict[str, str]:
    """item_id -> passage link, read from the benchmark.

    Needed for cluster-aware resampling: several Belebele questions can share a
    passage, so items are not always independent. The mapping is taken from the
    benchmark rather than from the result files, which do not record it.
    """
    if not os.path.exists(BENCH):
        return {}
    out: dict[str, str] = {}
    for line in open(BENCH, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out.setdefault(r["item_id"], r.get("link") or r["item_id"])
    return out


def available_models(task: str = "main") -> list[str]:
    out = []
    for f in sorted(os.listdir(RAW)):
        if f.startswith(task + "__") and f.endswith(".jsonl"):
            out.append(f[len(task) + 2:-6])
    return out


def _read(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_main(model: str, langs: list[str] | None = None) -> dict:
    """Return aligned per-language arrays for the 4-option main task."""
    langs = langs or LANGS
    rows = _read(os.path.join(RAW, f"main__{model}.jsonl"))
    by_lang: dict[str, dict[str, dict]] = {l: {} for l in langs}
    for r in rows:
        if r["language"] in by_lang:
            by_lang[r["language"]][r["item_id"]] = r
    common = sorted(set.intersection(*[set(v) for v in by_lang.values()]))
    keep = main_item_ids()
    if keep is not None:
        common = [i for i in common if i in keep]
    links = _links()
    out = {"item_ids": common, "langs": langs, "model": model,
           "link": np.array([links.get(i, i) for i in common], dtype=object)}
    for l in langs:
        recs = [by_lang[l][i] for i in common]
        out[l] = {
            "pred": np.array([r["pred_index"] for r in recs], dtype=int),
            "correct": np.array([r["correct"] for r in recs], dtype=float),
            "confidence": np.array([r["confidence"] for r in recs], dtype=float),
            "probs": np.array([r["probs"] for r in recs], dtype=float),
            "letter_logits": np.array([r["letter_logits"] for r in recs], dtype=float),
            "gold": np.array([r["gold_index"] for r in recs], dtype=int),
            "letter_mass": np.array([r["letter_mass"] for r in recs]),
            "n_tokens": np.array([r["n_tokens"] for r in recs]),
        }
    out["n_items"] = len(common)
    return out


def load_evidence(model: str, langs: list[str] | None = None) -> dict:
    """Return per-language arrays for conditions A and B of the 5-option task."""
    langs = langs or LANGS
    rows = _read(os.path.join(RAW, f"evidence__{model}.jsonl"))
    idx: dict[tuple, dict] = {}
    for r in rows:
        if r["language"] in langs:
            idx[(r["item_id"], r["language"], r["condition"])] = r
    common = sorted({k[0] for k in idx})
    keep = main_item_ids()
    if keep is not None:
        common = [i for i in common if i in keep]
    links = _links()
    out = {"item_ids": common, "langs": langs, "model": model}
    for l in langs:
        for cond in ("A", "B"):
            keys = [(i, l, cond) for i in common if (i, l, cond) in idx]
            ids = [k[0] for k in keys]
            recs = [idx[k] for k in keys]
            out[(l, cond)] = {
                "item_ids": ids,
                "link": np.array([links.get(i, i) for i in ids], dtype=object),
                "pred": np.array([r["pred_index"] for r in recs]),
                "correct": np.array([r["correct"] for r in recs], dtype=float),
                "confidence": np.array([r["confidence"] for r in recs]),
                "probs": np.array([r["probs"] for r in recs]),
                "gold": np.array([r["gold_index"] for r in recs]),
                "abstained": np.array([r["pred_index"] == 4 for r in recs]),
            }
    return out


def margin(letter_logits: np.ndarray) -> np.ndarray:
    """Top-1 minus top-2 option logit. Maps to margin/T under temperature scaling."""
    z = np.sort(np.asarray(letter_logits, dtype=float), axis=1)
    return z[:, -1] - z[:, -2]


def dev_test_split(item_ids: list[str], dev_frac: float = 0.4, seed: int = 7) -> dict:
    """Deterministic item-level split (grouped by item, so languages stay paired)."""
    import hashlib

    def h(i: str) -> float:
        return int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    dev = np.array([h(i) < dev_frac for i in item_ids], dtype=bool)
    return {"dev": dev, "test": ~dev}


def to_lang_dict(data: dict, key: str, langs: list[str] | None = None) -> dict:
    langs = langs or data["langs"]
    return {l: data[l][key] for l in langs}
