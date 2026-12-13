"""Generate all paper figures from saved results.

Every figure is drawn from files in results/tables/ or results/raw/, never from
hand-entered numbers.
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]
NAME = {"eng_Latn": "English", "fra_Latn": "French", "arb_Arab": "Arabic",
        "spa_Latn": "Spanish", "hin_Deva": "Hindi"}
COLORS = {"eng_Latn": "#1f4e79", "fra_Latn": "#c0504d", "arb_Arab": "#2e7d32",
          "spa_Latn": "#b8860b", "hin_Deva": "#6a3d9a"}
MARKERS = {"eng_Latn": "o", "fra_Latn": "s", "arb_Arab": "^", "spa_Latn": "D",
           "hin_Deva": "v"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

MODEL_LABEL = {
    "qwen25-1.5b": "Qwen2.5-1.5B", "qwen25-3b": "Qwen2.5-3B",
    "qwen3-4b": "Qwen3-4B", "phi4-mini": "Phi-4-mini",
}


def models_present() -> list[str]:
    p = os.path.join(TAB, "table3_calibration.csv")
    if not os.path.exists(p):
        return []
    return list(dict.fromkeys(pd.read_csv(p)["model"]))


def fig_accuracy():
    df = pd.read_csv(os.path.join(TAB, "table3_calibration.csv"))
    ms = models_present()
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    w = 0.8 / len(LANGS)
    for j, l in enumerate(LANGS):
        xs, ys, lo, hi = [], [], [], []
        for i, m in enumerate(ms):
            r = df[(df.model == m) & (df.language == l)]
            if r.empty:
                continue
            r = r.iloc[0]
            xs.append(i + (j - (len(LANGS) - 1) / 2) * w)
            ys.append(r.accuracy)
            lo.append(r.accuracy - r.acc_ci_low)
            hi.append(r.acc_ci_high - r.accuracy)
        ax.bar(xs, ys, width=w * 0.92, color=COLORS[l], label=NAME[l],
               yerr=[lo, hi], capsize=1.2, error_kw={"lw": 0.6})
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in ms], rotation=12)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, frameon=False, loc="lower left", handlelength=1.0,
              columnspacing=0.8)
    fig.savefig(os.path.join(FIG, "fig_accuracy.pdf"))
    plt.close(fig)


def fig_reliability():
    p = os.path.join(TAB, "table3_reliability.json")
    if not os.path.exists(p):
        return
    rel = json.load(open(p))
    ms = models_present()
    n = len(ms)
    fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        ax.plot([0, 1], [0, 1], ls=":", color="0.5", lw=0.8)
        for l in LANGS:
            rows = rel.get(f"{m}|{l}")
            if not rows:
                continue
            xs = [r["mean_conf"] for r in rows if r["n"] > 0]
            ys = [r["acc"] for r in rows if r["n"] > 0]
            ax.plot(xs, ys, marker=MARKERS[l], ms=2.2, lw=0.8, color=COLORS[l],
                    label=NAME[l])
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_title(MODEL_LABEL.get(m, m))
        ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False, handlelength=1.0, loc="upper left")
    fig.savefig(os.path.join(FIG, "fig_reliability.pdf"))
    plt.close(fig)


def fig_risk_coverage():
    p = os.path.join(TAB, "e3_curves.json")
    if not os.path.exists(p):
        return
    cur = json.load(open(p))
    ms = [m for m in cur]
    n = len(ms)
    fig, axes = plt.subplots(1, n, figsize=(2.0 * n, 1.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        for l in LANGS:
            if l not in cur[m]:
                continue
            cov = np.array(cur[m][l]["coverage"])
            risk = np.array(cur[m][l]["risk"])
            step = max(1, len(cov) // 300)
            ax.plot(cov[::step], risk[::step], lw=1.0, color=COLORS[l], label=NAME[l])
        ax.set_xlabel("Coverage")
        ax.set_title(MODEL_LABEL.get(m, m))
        ax.set_ylim(0, 0.55)
    axes[0].set_ylabel("Selective risk")
    axes[0].legend(frameon=False, handlelength=1.0, loc="upper left")
    fig.savefig(os.path.join(FIG, "fig_risk_coverage.pdf"))
    plt.close(fig)


def fig_clcd():
    p = os.path.join(TAB, "e2_item_level.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    ms = list(dict.fromkeys(df.model))
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    data, labels, colors = [], [], []
    for m in ms:
        d = df[df.model == m]
        data.append(d.clcd_logit.values)
        labels.append("all")
        colors.append("#1f4e79")
        sub = d[(d.all_correct == 1)]
        if len(sub) > 5:
            data.append(sub.clcd_logit.values)
            labels.append("all correct")
            colors.append("#7fa8c9")
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 0.8},
                    whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("0.3")
        patch.set_linewidth(0.5)
    ax.set_xticks(range(1, len(data) + 1))
    ax.set_xticklabels(labels, rotation=0, fontsize=6)
    ax.set_ylabel("CLCD (centred-logit scale)")
    ax.set_xlabel("  ".join(MODEL_LABEL.get(m, m) for m in ms))
    fig.savefig(os.path.join(FIG, "fig_clcd.pdf"))
    plt.close(fig)


def fig_evidence():
    p = os.path.join(TAB, "table6_evidence.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    ms = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    w = 0.8 / len(ms)
    for ax, col, title in [(axes[0], "abstain_rate_B", "Abstains (evidence deleted)"),
                           (axes[1], "confident_unsupported_rate_B",
                            "Confident unsupported answer")]:
        for i, m in enumerate(ms):
            d = df[df.model == m].set_index("language")
            xs = [j + (i - (len(ms) - 1) / 2) * w for j, l in enumerate(LANGS)]
            ys = [d.loc[l, col] if l in d.index else np.nan for l in LANGS]
            ax.bar(xs, ys, width=w * 0.9, label=MODEL_LABEL.get(m, m),
                   color=plt.cm.viridis(i / max(1, len(ms) - 1)))
        ax.set_xticks(range(len(LANGS)))
        ax.set_xticklabels([NAME[l][:3] for l in LANGS])
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, handlelength=0.9, fontsize=6)
    fig.savefig(os.path.join(FIG, "fig_evidence.pdf"))
    plt.close(fig)


def fig_consistency_matrix():
    p = os.path.join(TAB, "e2_matrices.json")
    if not os.path.exists(p):
        return
    mats = json.load(open(p))
    ms = list(mats)
    n = len(ms)
    fig, axes = plt.subplots(1, n, figsize=(1.75 * n, 1.9))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, ms):
        M = np.array(mats[m]["answer_agreement"])
        im = ax.imshow(M, vmin=0.5, vmax=1.0, cmap="Blues")
        ax.set_xticks(range(len(LANGS)))
        ax.set_yticks(range(len(LANGS)))
        ax.set_xticklabels([NAME[l][:3] for l in LANGS], rotation=45, fontsize=6)
        ax.set_yticklabels([NAME[l][:3] for l in LANGS], fontsize=6)
        for i in range(len(LANGS)):
            for j in range(len(LANGS)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.2,
                        color="white" if M[i, j] > 0.85 else "black")
        ax.set_title(MODEL_LABEL.get(m, m), fontsize=7)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, fraction=0.02)
    fig.savefig(os.path.join(FIG, "fig_consistency_matrix.pdf"))
    plt.close(fig)


def fig_interventions():
    p = os.path.join(TAB, "table7_interventions.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    ms = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    variants = ["none", "global", "language"]
    vlabel = {"none": "none", "global": "global T", "language": "per-lang T"}
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        d = df[df.variant == v]
        ece = [d[(d.model == m)].ece15.mean() for m in ms]
        risk = [d[(d.model == m)]["risk_at_0.7_margin"].mean() for m in ms]
        xs = np.arange(len(ms)) + (i - 1) * w
        axes[0].bar(xs, ece, width=w * 0.9, label=vlabel[v])
        axes[1].bar(xs, risk, width=w * 0.9, label=vlabel[v])
    for ax, t in zip(axes, ["Mean ECE", "Mean risk at 70% coverage"]):
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([MODEL_LABEL.get(m, m) for m in ms], rotation=15, fontsize=6)
        ax.set_title(t, fontsize=7)
    axes[0].legend(frameon=False, fontsize=6, handlelength=0.9)
    fig.savefig(os.path.join(FIG, "fig_interventions.pdf"))
    plt.close(fig)


def main() -> None:
    for fn in [fig_accuracy, fig_reliability, fig_risk_coverage, fig_clcd,
               fig_evidence, fig_consistency_matrix, fig_interventions]:
        try:
            fn()
            print("ok", fn.__name__)
        except Exception as e:  # noqa: BLE001
            print("skip", fn.__name__, type(e).__name__, e)


if __name__ == "__main__":
    main()
