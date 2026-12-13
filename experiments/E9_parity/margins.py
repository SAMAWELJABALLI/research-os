"""Top1 - top2 margin in fp32 of the items whose answer changes under fp16.

The decision run rejected fp16 on Brier and on answer flips, while the continuous
criteria passed with room to spare. This script asks the question that decides how
to read that rejection: on the items that change answer, how close were the two
best options in fp32? If the margin is a thousandth, the flip is a coin toss on an
item the model cannot resolve, not a precision effect on a settled answer.

The flip list is read from an E9 report, so only the relevant items are scored
again. A control sample of items that do not flip gives the comparison.

    uv run python experiments/E9_parity/margins.py \\
        --json results/logs/e9_decision_0.5b.json \\
        --model_id Qwen/Qwen2.5-0.5B-Instruct --engine hf --cand fp16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from experiments.E9_parity.run import hf_scores, mlx_scores  # noqa: E402
from src.metrics.loader import selection_sets  # noqa: E402

ITEM_FILE = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")


def items_for(ids: set[str], langs: list[str]) -> dict[str, list[dict]]:
    rows = [json.loads(line) for line in open(ITEM_FILE, encoding="utf-8")]
    rows = [r for r in rows if r["item_id"] in ids]
    out = {l: [] for l in langs}
    for it in rows:
        for lang in langs:
            L = it["langs"][lang]
            out[lang].append({"item_id": it["item_id"], "passage": L["passage"],
                              "question": L["question"], "options": list(L["options"]),
                              "gold_index": it["gold_index"]})
    return out


def margin_of(probs: list[float]) -> tuple[float, float, int, int]:
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top1, top2 = order[0], order[1]
    return probs[top1] - probs[top2], probs[top1], top1, top2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--model_id", required=True)
    ap.add_argument("--engine", default="hf", choices=["hf", "mlx"])
    ap.add_argument("--ref", default="fp32")
    ap.add_argument("--cand", default="fp16")
    ap.add_argument("--control", type=int, default=50,
                    help="nombre d'items non retournés à scorer pour comparaison")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = json.load(open(args.json, encoding="utf-8"))
    langs = report["langs"]
    model = report["models"][args.model_id]
    ref = model["runs"][f"{args.engine}/{args.ref}"]["metrics"]["pred"]
    cand = model["runs"][f"{args.engine}/{args.cand}"]["metrics"]["pred"]
    ids = report["sample"]["item_ids"]

    flips, stable = [], []
    for lang in langs:
        for i, (a, b) in enumerate(zip(ref[lang], cand[lang])):
            (flips if a != b else stable).append((lang, i))

    rng = random.Random(args.seed)
    control = rng.sample(stable, min(args.control, len(stable)))
    wanted = {lang: sorted({i for l, i in flips + control if l == lang}) for lang in langs}
    ids_by_lang = {lang: [ids[i] for i in wanted[lang]] for lang in langs}

    subset = items_for({x for v in ids_by_lang.values() for x in v}, langs)
    subset = {lang: [it for it in subset[lang] if it["item_id"] in set(ids_by_lang[lang])]
              for lang in langs}

    device = args.device
    if device == "auto":
        import torch
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    run = (hf_scores(args.model_id, "float32", False, subset, device)
           if args.engine == "hf" else mlx_scores(args.model_id, "float32", False, subset))

    pos = {lang: {it["item_id"]: k for k, it in enumerate(subset[lang])} for lang in langs}
    rows = []
    for lang, i in flips + control:
        item_id = ids[i]
        probs = run["by_lang"][lang][pos[lang][item_id]]["probs"]
        m, p1, t1, t2 = margin_of(probs)
        rows.append({"language": lang, "index": i, "item_id": item_id,
                     "flipped": (lang, i) in set(flips),
                     "margin": m, "p_top1": p1, "top1": t1, "top2": t2,
                     "probs": probs})

    f = np.array([r["margin"] for r in rows if r["flipped"]])
    c = np.array([r["margin"] for r in rows if not r["flipped"]])
    print(f"\nmarge top1 − top2 en fp32 ({args.engine}, {len(f)} items retournés, "
          f"{len(c)} témoins)")
    print(f"  retournés : médiane {np.median(f):.4f}  p25 {np.percentile(f,25):.4f}"
          f"  p75 {np.percentile(f,75):.4f}  max {f.max():.4f}")
    print(f"  témoins   : médiane {np.median(c):.4f}  p25 {np.percentile(c,25):.4f}"
          f"  p75 {np.percentile(c,75):.4f}  max {c.max():.4f}")
    for thr in (0.01, 0.02, 0.05):
        print(f"  marge < {thr:.2f} : retournés {(f < thr).mean()*100:5.1f} %  "
              f"témoins {(c < thr).mean()*100:5.1f} %")
    print("\n  item                langue      marge   p_top1  p_top2   options")
    for r in sorted(rows, key=lambda x: x["margin"]):
        if r["flipped"]:
            print(f"  {r['item_id']:12} {r['language']:10} {r['margin']:.4f}  "
                  f"{r['p_top1']:.4f}  {r['probs'][r['top2']]:.4f}   "
                  f"{r['top1']}/{r['top2']}")

    out = args.out or os.path.join(
        ROOT, "results", "logs",
        f"margins__{args.engine}__{os.path.basename(args.model_id)}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"model_id": args.model_id, "engine": args.engine,
                   "ref": args.ref, "cand": args.cand, "device": device,
                   "n_flipped": len(f), "n_control": len(c),
                   "margin_flipped": {"median": float(np.median(f)),
                                      "p25": float(np.percentile(f, 25)),
                                      "p75": float(np.percentile(f, 75)),
                                      "max": float(f.max())},
                   "margin_control": {"median": float(np.median(c)),
                                      "p25": float(np.percentile(c, 25)),
                                      "p75": float(np.percentile(c, 75)),
                                      "max": float(c.max())},
                   "rows": rows}, fh, indent=1)
    print(f"\nécrit {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
