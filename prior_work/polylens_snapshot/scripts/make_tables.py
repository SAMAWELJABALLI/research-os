"""Render LaTeX tables from results/tables/*.csv.

No number in the manuscript is typed by hand: every table is generated here.
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
OUT = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT, exist_ok=True)

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]
NAME = {"eng_Latn": "English", "fra_Latn": "French", "arb_Arab": "Arabic",
        "spa_Latn": "Spanish", "hin_Deva": "Hindi"}
MLAB = {"qwen25-1.5b": "Qwen2.5-1.5B", "qwen25-3b": "Qwen2.5-3B",
        "qwen3-4b": "Qwen3-4B", "phi4-mini": "Phi-4-mini"}


def f(x, nd=3):
    try:
        if x != x:
            return "--"
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write(name, body):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(body)
    print("wrote", name)


def table3():
    df = pd.read_csv(os.path.join(TAB, "table3_calibration.csv"))
    rows = []
    for m in dict.fromkeys(df.model):
        d = df[df.model == m].set_index("language")
        n = len(d)
        for k, l in enumerate(LANGS):
            if l not in d.index:
                continue
            r = d.loc[l]
            lead = (f"\\multirow{{{n}}}{{*}}{{{MLAB.get(m, m)}}}" if k == 0 else "")
            rows.append(
                f"{lead} & {NAME[l]} & {f(r.accuracy)} & "
                f"[{f(r.acc_ci_low)}, {f(r.acc_ci_high)}] & {f(r.ece15)} & "
                f"{f(r.brier)} & {f(r.nll)} & {f(r.mean_confidence)} \\\\")
        rows.append("\\midrule")
    if rows:
        rows[-1] = "\\bottomrule"
    body = ("\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
            "Model & Language & Acc. & 95\\% CI & ECE & Brier & NLL & Conf. \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\end{tabular}\n")
    write("table3_calibration.tex", body)


def table4():
    df = pd.read_csv(os.path.join(TAB, "table4_consistency.csv"))
    rows = []
    for _, r in df.iterrows():
        rows.append(
            f"{MLAB.get(r.model, r.model)} & {f(r.clcd_prob, 4)} & "
            f"[{f(r.clcd_prob_low, 4)}, {f(r.clcd_prob_high, 4)}] & "
            f"{f(r.clcd_logit)} & {f(r.sub_same_answer_and_correct_clcd_logit)} & "
            f"{int(r.sub_same_answer_and_correct_n)} & "
            f"{f(r.pattern_all_same_answer / r.pattern_n)} \\\\")
    body = ("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
            "Model & $\\clcd$ & 95\\% CI & $\\clcd^{\\ell}$ & "
            "$\\clcd^{\\ell}$ (same+correct) & $n$ & same ans. \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("table4_consistency.tex", body)


def table5():
    df = pd.read_csv(os.path.join(TAB, "table5_selective.csv"))
    rows = []
    for m in dict.fromkeys(df.model):
        d = df[(df.model == m) & (df.policy == "matched_coverage")]
        gap = d[d.coverage == 0.7]
        g = gap.iloc[0] if len(gap) else None
        cells = []
        for l in LANGS:
            r = d[(d.language == l) & (d.coverage == 0.7)]
            cells.append(f(r.selective_risk.iloc[0]) if len(r) else "--")
        aur = [f(d[d.language == l].aurc.iloc[0]) if len(d[d.language == l]) else "--"
               for l in LANGS]
        rows.append(f"{MLAB.get(m, m)} & " + " & ".join(cells) + " & " +
                    (f"{f(g.risk_gap)} [{f(g.gap_ci_low)}, {f(g.gap_ci_high)}]"
                     if g is not None else "--") + " & " + " & ".join(aur) + " \\\\")
    body = ("\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n"
            " & \\multicolumn{5}{c}{Selective risk at 70\\% coverage} & & "
            "\\multicolumn{5}{c}{AURC} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){8-12}\n"
            "Model & En & Fr & Ar & Es & Hi & gap [95\\% CI] & En & Fr & Ar & Es & Hi \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("table5_selective.tex", body)


def table6():
    df = pd.read_csv(os.path.join(TAB, "table6_evidence.csv"))
    rows = []
    for m in dict.fromkeys(df.model):
        d = df[df.model == m].set_index("language")
        n = len(d)
        for k, l in enumerate(LANGS):
            if l not in d.index:
                continue
            r = d.loc[l]
            lead = (f"\\multirow{{{n}}}{{*}}{{{MLAB.get(m, m)}}}" if k == 0 else "")
            rows.append(
                f"{lead} & {NAME[l]} & {f(r.abstain_rate_A)} & {f(r.abstain_rate_B)} & "
                f"{f(r.unsupported_rate_B)} & {f(r.confident_unsupported_rate_B)} & "
                f"{f(r.confidence_on_unsupported)} & {f(r.detection_auroc)} \\\\")
        rows.append("\\midrule")
    if rows:
        rows[-1] = "\\bottomrule"
    body = ("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
            "Model & Lang. & Abstain A & Abstain B & Unsupp. B & Conf.\\ unsupp. & "
            "Conf.\\ unsupp.\\ (mean) & AUROC \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\end{tabular}\n")
    write("table6_evidence.tex", body)


def table7():
    df = pd.read_csv(os.path.join(TAB, "table7_interventions.csv"))
    rows = []
    for m in dict.fromkeys(df.model):
        for v in ["none", "global", "language"]:
            d = df[(df.model == m) & (df.variant == v)]
            if d.empty:
                continue
            rows.append(
                f"{MLAB.get(m, m) if v == 'none' else ''} & {v} & "
                f"{f(d.temperature.mean(), 2)} & {f(d.ece15.mean())} & "
                f"{f(d.brier.mean())} & {f(d.nll.mean())} & {f(d.clcd_prob.mean(), 4)} & "
                f"{f(d.aurc_margin.mean())} & {f(d['risk_at_0.7_margin'].mean())} \\\\")
        rows.append("\\midrule")
    if rows:
        rows[-1] = "\\bottomrule"
    body = ("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
            "Model & Scaling & $T$ & ECE & Brier & NLL & $\\clcd$ & AURC & Risk@0.7 \\\\\n"
            "\\midrule\n" + "\n".join(rows) + "\n\\end{tabular}\n")
    write("table7_interventions.tex", body)


def table8():
    df = pd.read_csv(os.path.join(TAB, "table8_ablation.csv"))
    rows = []
    ext = df[df.comparison.isin(["letter_vs_textscore", "letter_vs_verbalized"])]
    for _, r in ext.iterrows():
        rows.append(
            f"{MLAB.get(r.model, r.model)} & {NAME.get(r.language, r.language)} & "
            f"{str(r.comparison).replace('letter_vs_', 'vs ')} & {int(r.n)} & "
            f"{f(r.acc_letter)}/{f(r.acc_other)} & {f(r.ece_letter)}/{f(r.ece_other)} & "
            f"{f(r.auroc_letter)}/{f(r.auroc_other)} & {f(r.spearman, 2)} \\\\")
    if rows:
        body = ("\\begin{tabular}{@{}lllcccc@{}}\n\\toprule\n"
                "Model & Lang. & Comparison & $n$ & Acc. & ECE & AUROC \\\\\n\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
        write("table_extraction.tex", body)

    rows = []
    b = df[df.comparison == "binning"]
    for _, r in b.iterrows():
        rows.append(
            f"{MLAB.get(r.model, r.model)} & {NAME.get(r.language, r.language)} & "
            f"{f(r.ece_bins10)} & {f(r.ece_bins15)} & {f(r.ece_bins20)} & "
            f"{f(r.ece_adaptive15)} & {f(r.letter_mass_mean, 4)} & "
            f"{f(r.frac_conf_gt_0.99, 2)} \\\\")
    rows2 = []
    s = df[df.comparison == "language_subset"]
    for _, r in s.iterrows():
        rows2.append(
            f"{MLAB.get(r.model, r.model)} & {r.language_name} & {int(r.n)} & "
            f"{f(r.clcd_prob, 4)} & [{f(r.clcd_ci_low, 4)}, {f(r.clcd_ci_high, 4)}] \\\\")
    body = ("\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
            "Model & Lang. & ECE$_{10}$ & ECE$_{15}$ & ECE$_{20}$ & ECE$^{\\mathrm{em}}_{15}$ "
            "& letter mass & $\\Pr[c>0.99]$ \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("table8_binning.tex", body)
    body2 = ("\\begin{tabular}{@{}llccc@{}}\n\\toprule\n"
             "Model & Languages & $n$ & $\\clcd$ & 95\\% CI \\\\\n\\midrule\n"
             + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}\n")
    write("table8_subsets.tex", body2)


def main() -> None:
    for fn in [table3, table4, table5, table6, table7, table8]:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print("skip", fn.__name__, type(e).__name__, e)


if __name__ == "__main__":
    main()
