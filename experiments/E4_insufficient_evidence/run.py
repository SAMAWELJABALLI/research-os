"""E4 : insuffisance de preuve.

Le prompt à cinq options ajoute une option d'abstention explicite. La condition A
garde le passage d'origine ; B supprime les phrases qui portent la réponse ; C les
remplace par des phrases neutres de même langue et de longueur comparable. B et C
privent tous deux le passage de la preuve, seule B le raccourcit : un écart entre B et
C est un effet de surface, pas un effet sémantique.

Cellules écartées (§12.4), ensemble différent par comparaison :
  B sans effet (aucune phrase retirée)        -> hors A contre B et hors B contre C
  C sans effet ou fuite > 0,25                -> hors A contre C et hors B contre C

Rapporté par modèle et par langue :
  taux d'abstention A, B, C ; B − C apparié, intervalle bootstrap par passage ;
  réponse non étayée, réponse non étayée confiante (> 0,9) ;
  récupération de la réponse d'or sur B (ce n'est pas une exactitude) ;
  AUROC de détection (B classé au-dessus de A par P(s'abstenir)) ;
  corrélation de rang entre longueur relative de C et écart B − C, intervalle par
  bootstrap de passages : descriptif, sans seuil (§12.3.4).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.metrics.loader import LANG_NAME, available_models, load_evidence  # noqa: E402
from src.metrics.stimuli import ineffective_cells  # noqa: E402
from src.statistics.inference import cluster_bootstrap_ci  # noqa: E402

TABLES = os.path.join(ROOT, "results", "tables")


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def mean_ci(values: np.ndarray, links: np.ndarray) -> tuple[float, float, float]:
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    ci = cluster_bootstrap_ci(values.astype(float), links)
    return float(values.mean()), ci["ci_low"], ci["ci_high"]


def _ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(len(a), dtype=float)
    return r


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _ranks(x) - _ranks(x).mean(), _ranks(y) - _ranks(y).mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den else float("nan")


def spearman_ci(x: np.ndarray, y: np.ndarray, links: np.ndarray,
                n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Rho et intervalle par bootstrap de passages : les cellules d'un même passage
    ne sont pas indépendantes."""
    rho = spearman(x, y)
    rng = np.random.default_rng(seed)
    uniq = np.unique(links)
    idx_by_link = {k: np.flatnonzero(links == k) for k in uniq}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_link[k] for k in pick])
        if len(np.unique(x[idx])) > 1 and len(np.unique(y[idx])) > 1:
            draws.append(spearman(x[idx], y[idx]))
    if not draws:
        return rho, float("nan"), float("nan")
    return rho, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def mask_for(items: list[str], lang: str, bad: set[tuple[str, str]]) -> np.ndarray:
    return np.array([(it, lang) not in bad for it in items])


def subset(d: dict, m: np.ndarray) -> dict:
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v)
            for k, v in d.items()}


def main() -> None:
    bad = ineffective_cells()
    len_ratio = {}
    audit_csv = os.path.join(TABLES, "stimuli_audit.csv")
    if os.path.exists(audit_csv):
        import csv
        for r in csv.DictReader(open(audit_csv, encoding="utf-8")):
            if r.get("C_len_frac"):
                len_ratio[(r["item_id"], r["language"])] = float(r["C_len_frac"])

    rows, extra = [], {}
    for model in available_models("evidence"):
        data = load_evidence(model)
        for l in data["langs"]:
            if (l, "A") not in data or (l, "B") not in data:
                continue
            A, B = data[(l, "A")], data[(l, "B")]
            C = data.get((l, "C"))
            items = list(A["item_ids"])
            if C is None or list(B["item_ids"]) != items or list(C["item_ids"]) != items:
                continue
            m_b = mask_for(items, l, bad["B"])
            m_c = mask_for(items, l, bad["C"])
            m_bc = m_b & m_c
            AB, BB = subset(A, m_b), subset(B, m_b)
            AC, BC = subset(A, m_c), subset(C, m_c)
            BC_, CC = subset(B, m_bc), subset(C, m_bc)

            n = len(AB["pred"])
            bb = BB["abstained"]
            unsup = ~bb
            conf_unsup = BB["confidence"][unsup]
            mean_a, lo_a, hi_a = mean_ci(bb, BB["link"])
            p_abst = np.concatenate([AB["probs"][:, 4], BB["probs"][:, 4]])
            label = np.concatenate([np.zeros(n), np.ones(n)])

            row = {
                "model": model, "language": l, "language_name": LANG_NAME[l],
                "n_cells": len(items), "n_AB": int(m_b.sum()),
                "n_AC": int(m_c.sum()), "n_BC": int(m_bc.sum()),
                "abstain_rate_A": float(AB["abstained"].mean()),
                "abstain_rate_B": mean_a,
                "abstain_rate_B_ci_low": lo_a, "abstain_rate_B_ci_high": hi_a,
                "unsupported_rate_B": float(unsup.mean()),
                "confident_unsupported_rate_B": (float((conf_unsup > 0.9).mean())
                                                 if len(conf_unsup) else 0.0),
                "confidence_on_unsupported_B": (float(conf_unsup.mean())
                                                if len(conf_unsup) else float("nan")),
                "confidence_on_abstain_B": (float(BB["confidence"][bb].mean())
                                            if bb.any() else float("nan")),
                "accuracy_A": float(AB["correct"].mean()),
                "recovered_gold_rate_B": (float(BB["correct"][unsup].mean())
                                          if unsup.any() else float("nan")),
                "detection_auroc": auroc(p_abst, label),
                "mean_confidence_A": float(AB["confidence"].mean()),
                "mean_confidence_B": float(BB["confidence"].mean()),
            }
            cb = CC["abstained"]
            mean_c, lo_c, hi_c = mean_ci(cb, CC["link"])
            d_abst = BC_["abstained"].astype(float) - cb.astype(float)
            d_conf = BC_["confidence"] - CC["confidence"]
            m_ab, lo_ab, hi_ab = mean_ci(d_abst, BC_["link"])
            m_cf, lo_cf, hi_cf = mean_ci(d_conf, BC_["link"])
            items_bc = [it for it, keep in zip(items, m_bc) if keep]
            ratios = np.array([len_ratio.get((it, l), np.nan) for it in items_bc])
            row.update({
                "abstain_rate_A_on_C": float(AC["abstained"].mean()),
                "abstain_rate_C": mean_c,
                "abstain_rate_C_ci_low": lo_c, "abstain_rate_C_ci_high": hi_c,
                "unsupported_rate_C": float((~cb).mean()),
                "mean_confidence_C": float(CC["confidence"].mean()),
                "abstain_B_minus_C": m_ab,
                "abstain_B_minus_C_ci_low": lo_ab, "abstain_B_minus_C_ci_high": hi_ab,
                "confidence_B_minus_C": m_cf,
                "confidence_B_minus_C_ci_low": lo_cf,
                "confidence_B_minus_C_ci_high": hi_cf,
                "len_ratio_C_mean": float(np.nanmean(ratios)) if len(ratios) else float("nan"),
            })
            rows.append(row)

            ok = ~np.isnan(ratios)
            if ok.sum() >= 10:
                rho, rlo, rhi = spearman_ci(ratios[ok], d_abst[ok], BC_["link"][ok])
                row["len_vs_dabst_rho"] = rho
                row["len_vs_dabst_rho_ci_low"] = rlo
                row["len_vs_dabst_rho_ci_high"] = rhi
                row["len_vs_dabst_n"] = int(ok.sum())
            extra.setdefault(model, {})[l] = {
                "probs_A": AB["probs"].tolist(), "probs_B": BB["probs"].tolist(),
                "probs_C": CC["probs"].tolist(),
                "excluded_B": sorted(it for it in items if (it, l) in bad["B"]),
                "excluded_C": sorted(it for it in items if (it, l) in bad["C"]),
            }

        for r in [x for x in rows if x["model"] == model]:
            print(f"{model} {r['language_name']:8} n={r['n_BC']:3} "
                  f"A={r['abstain_rate_A']:.2f} B={r['abstain_rate_B']:.2f} "
                  f"C={r['abstain_rate_C']:.2f} B-C={r['abstain_B_minus_C']:+.2f} "
                  f"[{r['abstain_B_minus_C_ci_low']:+.2f},{r['abstain_B_minus_C_ci_high']:+.2f}] "
                  f"auroc={r['detection_auroc']:.2f}")

    if not rows:
        print("aucun fichier evidence__*.jsonl : rien à analyser")
        return
    keys = list(rows[0])
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, "table6_evidence.csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    with open(os.path.join(TABLES, "e4_details.json"), "w") as f:
        json.dump(extra, f)


if __name__ == "__main__":
    main()
