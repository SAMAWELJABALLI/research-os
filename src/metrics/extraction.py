"""Deux signaux de confiance comparés sur les mêmes items.

Un signal « lettres » (softmax sur les logits des lettres A–E) et un signal
secondaire (vraisemblance de l'option complète, ou pourcentage verbalisé). Les deux
sont appariés par (item_id, langue) : seuls les items présents des deux côtés
entrent dans la comparaison, et une ligne manquante est comptée, pas devinée.
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from src.metrics.calibration import ece

COLUMNS = ["model", "language", "comparison", "n", "n_total",
           "acc_letter", "acc_other", "ece_letter", "ece_other",
           "auroc_letter", "auroc_other", "spearman"]


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _index(rows: list[dict], condition: str | None) -> dict[tuple[str, str], dict]:
    out = {}
    for r in rows:
        if condition is not None and r.get("condition") != condition:
            continue
        out[(r["item_id"], r["language"])] = r
    return out


def pair(letter_rows: list[dict], other_rows: list[dict],
         condition: str | None = None, require_parse: bool = False) -> list[dict]:
    """Apparie les deux fichiers ; `require_parse` écarte les échecs de format."""
    a = _index(letter_rows, condition)
    b = _index(other_rows, condition)
    out = []
    for key in sorted(set(a) & set(b)):
        o = b[key]
        if require_parse and not o.get("parse_ok", False):
            continue
        if o.get("confidence") is None:
            continue
        out.append({
            "item_id": key[0], "language": key[1],
            "conf_letter": float(a[key]["confidence"]),
            "conf_other": float(o["confidence"]),
            "correct_letter": float(a[key]["correct"]),
            "correct_other": float(o["correct"]),
        })
    return out


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    # moyenne des rangs pour les ex æquo, sinon le coefficient est faux
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inverse, ranks)
    return (sums / counts)[inverse]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def summarise(pairs: list[dict], n_total: int) -> dict:
    if not pairs:
        return {"n": 0, "n_total": n_total, "acc_letter": float("nan"),
                "acc_other": float("nan"), "ece_letter": float("nan"),
                "ece_other": float("nan"), "auroc_letter": float("nan"),
                "auroc_other": float("nan"), "spearman": float("nan")}
    conf_l = np.array([p["conf_letter"] for p in pairs])
    conf_o = np.array([p["conf_other"] for p in pairs])
    cor_l = np.array([p["correct_letter"] for p in pairs])
    cor_o = np.array([p["correct_other"] for p in pairs])
    return {
        "n": len(pairs), "n_total": n_total,
        "acc_letter": float(cor_l.mean()), "acc_other": float(cor_o.mean()),
        "ece_letter": ece(conf_l, cor_l), "ece_other": ece(conf_o, cor_o),
        "auroc_letter": auroc(conf_l, cor_l), "auroc_other": auroc(conf_o, cor_o),
        "spearman": spearman(conf_l, conf_o),
    }


def write_rows(path: str, rows: list[dict], comparison: str) -> None:
    """Écrit ou fusionne : une ligne par (modèle, langue, comparaison)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keep: dict[tuple, dict] = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                keep[(r["model"], r["language"], r["comparison"])] = r
    for r in rows:
        r = {**r, "comparison": comparison}
        keep[(r["model"], r["language"], comparison)] = r
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for key in sorted(keep):
            w.writerow({k: keep[key].get(k, "") for k in COLUMNS})
