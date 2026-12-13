"""Generate the numerical-precision appendix from E9 reports.

Input: one or more E9 JSON reports. Output: a LaTeX file with two tables, meant to
be \\input from the appendix.

  table 1  per model, engine and precision: mean ECE, the three decision
           quantities, the share of changed answers, and the verdict of §12.1
  table 2  ECE per language, which is what the paper actually reports

The fp32 rows are the reference and carry no deltas. bf16 is descriptive: it was
measured, it is not a candidate.

    uv run python experiments/E9_parity/appendix.py \\
        --reports results/logs/e9_decision_0.5b.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

LANG_LABEL = {"eng_Latn": "en", "fra_Latn": "fr", "arb_Arab": "ar",
              "spa_Latn": "es", "hin_Deva": "hi"}
PREC_LABEL = {"fp32": "fp32", "fp16": "fp16", "bf16": "bf16",
              "fp16_head32": "fp16+t\\^ete fp32", "bf16_head32": "bf16+t\\^ete fp32"}
ORDER = ["fp32", "fp16", "fp16_head32", "bf16", "bf16_head32"]


def upper_abs(ci: dict) -> float:
    return max(abs(ci["ci_low"]), abs(ci["ci_high"]))


def worst(d: dict) -> float:
    return max(upper_abs(ci) for ci in d.values())


def cell_rows(model: dict, model_id: str, langs: list[str]) -> list[dict]:
    rows = []
    for engine in ("hf", "mlx"):
        for prec in ORDER:
            key = f"{engine}/{prec}"
            if key not in model["runs"]:
                continue
            m = model["runs"][key]["metrics"]
            rep = model.get("precision", {}).get(key)
            v = model.get("verdicts", {}).get(key, {})
            rows.append({
                "model": model_id, "engine": engine, "prec": prec,
                "ece_mean": sum(m["ece"].values()) / len(m["ece"]),
                "ece": m["ece"],
                "conf": worst(rep["conf"]) if rep else None,
                "bias": worst(rep["bias_pair"]) if rep else None,
                "brier": worst(rep["brier"]) if rep else None,
                "flips": rep["flips_total"] if rep else None,
                "verdict": ("---" if prec == "fp32" else
                            ("adopt\\'e" if v.get("adopted") else
                             ("refus\\'e" if v.get("decides") else "descriptif"))),
            })
    return rows


def fmt(x, nd=4):
    return "---" if x is None else f"{x:.{nd}f}".replace(".", ",")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "appendix",
                                                  "precision_numerique.tex"))
    args = ap.parse_args()

    rows = []
    for path in args.reports:
        report = json.load(open(path, encoding="utf-8"))
        for model_id, model in report["models"].items():
            rows += cell_rows(model, model_id.split("/")[-1], report["langs"])
    langs = sorted({l for r in rows for l in r["ece"]})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lines = [
        "% Généré par experiments/E9_parity/appendix.py — ne pas éditer à la main.",
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\begin{tabular}{llrrrrrrl}",
        "\\toprule",
        "Modèle & Moteur & Précision & ECE moy. & $\\Delta$conf & $\\Delta$biais"
        " & $\\Delta$Brier & réponses changées & verdict \\\\",
        "\\midrule",
    ]
    last = None
    for r in rows:
        if last is not None and r["model"] != last:
            lines.append("\\midrule")
        last = r["model"]
        lines.append(
            f"{r['model']} & {r['engine']} & {PREC_LABEL[r['prec']]} & "
            f"{fmt(r['ece_mean'], 3)} & {fmt(r['conf'])} & {fmt(r['bias'])} & "
            f"{fmt(r['brier'])} & "
            + ("---" if r["flips"] is None else f"{100*r['flips']:.1f}\\,\\%".replace(".", ","))
            + f" & {r['verdict']} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Précision numérique des moteurs. Référence : fp32, même moteur, "
        "mêmes items. $\\Delta$conf, $\\Delta$biais et $\\Delta$Brier sont les bornes "
        "supérieures des intervalles bootstrap à 95\\,\\% des critères du §12.1 "
        "(seuils : 0,005 ; 0,005 ; 0,002), « réponses changées » est la part d'items "
        "dont l'option choisie diffère de fp32. bf16 est mesuré à titre descriptif et "
        "n'était pas candidat.}",
        "\\label{tab:precision}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering\\small",
        "\\begin{tabular}{llr" + "r" * len(langs) + "}",
        "\\toprule",
        "Modèle & Moteur/précision & ECE moy. & "
        + " & ".join(LANG_LABEL.get(l, l) for l in langs) + " \\\\",
        "\\midrule",
    ]
    last = None
    for r in rows:
        if last is not None and r["model"] != last:
            lines.append("\\midrule")
        last = r["model"]
        lines.append(
            f"{r['model']} & {r['engine']}/{PREC_LABEL[r['prec']]} & "
            f"{fmt(r['ece_mean'], 3)} & "
            + " & ".join(fmt(r["ece"][l], 3) for l in langs) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{ECE par langue et par précision (15 tranches d'égale largeur, "
        "confiance de l'option choisie). L'ECE est rapportée à titre descriptif : le "
        "§12.1 a établi qu'à cette taille d'échantillon elle ne peut pas servir de "
        "critère, un déplacement d'item entre deux tranches suffisant à la déplacer "
        "de plusieurs points.}",
        "\\label{tab:precision-ece}",
        "\\end{table}",
    ]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"écrit {os.path.relpath(args.out, ROOT)} ({len(rows)} lignes)")


if __name__ == "__main__":
    main()
