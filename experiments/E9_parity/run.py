"""E9 — precision of the engines, measured on the metrics we publish.

bf16 moves individual probabilities by up to 6 points on uncertain items; fp16 by
about 1. The number that decides is not the per-item gap but the effect on ECE and
CLCD, per language and between languages, because that is what the paper reports
and what H1-H5 test. Criterion: docs/06_critere_precision.md, written and committed
before this script was run.

Modes per engine:

  fp32          reference
  bf16          weights and logits in bf16
  bf16_head32   bf16 weights, final hidden state and head in fp32
  fp16          weights and logits in fp16 (10 mantissa bits against 8 for bf16)
  fp16_head32   fp16 weights, fp32 head

Usage:

    uv sync --extra mlx --extra transformers
    uv run python experiments/E9_parity/run.py --models Qwen/Qwen2.5-0.5B-Instruct \\
        --n_items 50
    uv run python experiments/E9_parity/run.py --models <id> --candidate   # 20 items
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import platform
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.inference.prompts import build_prompt  # noqa: E402
from src.metrics.calibration import ece  # noqa: E402
from src.metrics.precision import precision_report, summary_line  # noqa: E402
from src.metrics.loader import selection_sets  # noqa: E402

ITEM_FILE = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]
N_BINS = 15
TOLERANCE = 0.01  # one percentage point, see docs/06_critere_precision.md
MASS_RANGE = (0.9, 1.0001)

MODES = {"fp32": ("float32", False),
         "bf16": ("bfloat16", False),
         "bf16_head32": ("bfloat16", True),
         "fp16": ("float16", False),
         "fp16_head32": ("float16", True)}


def versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version(), "machine": platform.machine(),
           "platform": platform.platform()}
    for pkg in ("torch", "transformers", "mlx", "mlx-lm", "numpy"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def load_items(n: int, langs: list[str], subset: str = "retained",
               seed: int = 20261213) -> dict[str, list[dict]]:
    """Draw n items from `subset`, deterministically, and align them by language.

    The draw is seeded rather than taken as a prefix: belebele_parallel.jsonl is
    ordered by passage URL, so the first hundred items are the alphabetically first
    passages — a topic-biased sample. The seed is fixed in the pre-registration
    (§12.1.1) and the drawn ids are written to the report.
    """
    rows = [json.loads(line) for line in open(ITEM_FILE, encoding="utf-8")]
    if subset != "all":
        keep = selection_sets()[subset]
        if not keep:
            raise FileNotFoundError("data/selection_bias/selection_audit.jsonl absent")
        rows = [r for r in rows if r["item_id"] in keep]
    if n < len(rows):
        picked = set(random.Random(seed).sample([r["item_id"] for r in rows], n))
        rows = [r for r in rows if r["item_id"] in picked]
    rows = rows[:n]
    out = {l: [] for l in langs}
    for it in rows:
        for lang in langs:
            L = it["langs"][lang]
            out[lang].append({"item_id": it["item_id"], "passage": L["passage"],
                              "question": L["question"], "options": list(L["options"]),
                              "gold_index": it["gold_index"]})
    return out


def hf_scores(model_id: str, dtype_name: str, head_fp32: bool,
              items: dict[str, list[dict]], device: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.inference.scoring import head_fp32_weight, score_options

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
             "float16": torch.float16}[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
    model.to(device).eval()
    head = head_fp32_weight(model) if head_fp32 else None
    param = next(model.parameters())
    info = {"engine": "hf", "precision": dtype_name,
            "head": "float32" if head_fp32 else "model",
            "device": str(param.device), "param_dtype": str(param.dtype)}
    by_lang = {}
    for lang, rows in items.items():
        out = []
        for it in rows:
            prompt = build_prompt(tok, it["passage"], it["question"], it["options"])
            sc = score_options(model, tok, prompt, len(it["options"]), head=head)
            sc["gold_index"] = it["gold_index"]
            sc["item_id"] = it["item_id"]
            out.append(sc)
        by_lang[lang] = out
    del model, head
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return {"info": info, "by_lang": by_lang}


def mlx_scores(model_id: str, precision: str, head_fp32: bool,
               items: dict[str, list[dict]]) -> dict:
    import mlx.core as mx

    from src.inference import mlx_backend

    model, tok = mlx_backend.load(model_id)
    loaded = mlx_backend.param_dtypes(model)
    mlx_backend.to_dtype(model, {"float32": mx.float32, "bfloat16": mx.bfloat16,
                                 "float16": mx.float16}[precision])
    head = mlx_backend.head_fp32_weight(model) if head_fp32 else None
    info = {"engine": "mlx", "precision": precision,
            "head": "float32" if head_fp32 else "model",
            "device": str(mx.default_device()),
            "param_dtypes_on_load": loaded,
            "param_dtypes_after": mlx_backend.param_dtypes(model)}
    by_lang = {}
    for lang, rows in items.items():
        out = []
        for it in rows:
            prompt = build_prompt(tok, it["passage"], it["question"], it["options"])
            sc = mlx_backend.score_batch(model, tok, [prompt], len(it["options"]),
                                         head=head)[0]
            sc["gold_index"] = it["gold_index"]
            sc["item_id"] = it["item_id"]
            out.append(sc)
        by_lang[lang] = out
    del model, head
    gc.collect()
    mx.clear_cache()
    return {"info": info, "by_lang": by_lang}


def logprobs(row: dict) -> list[float]:
    m = max(row["letter_logits"])
    z = m + math.log(sum(math.exp(v - m) for v in row["letter_logits"]))
    return [v - z for v in row["letter_logits"]]


def metrics(run: dict, langs: list[str]) -> dict:
    """ECE and CLCD per language, and their pairwise terms."""
    conf, correct = {}, {}
    for lang in langs:
        rows = run["by_lang"][lang]
        conf[lang] = np.array([max(r["probs"]) for r in rows])
        correct[lang] = np.array([int(max(range(len(r["probs"])),
                                         key=r["probs"].__getitem__) == r["gold_index"])
                                  for r in rows])
    ece_l = {l: ece(conf[l], correct[l], n_bins=N_BINS) for l in langs}
    stack = np.stack([conf[l] for l in langs], axis=1)
    clcd_l = {l: float(np.mean(np.abs(stack[:, i] - stack.mean(axis=1))))
              for i, l in enumerate(langs)}
    pair_clcd, pair_ece_gap = {}, {}
    for i, j in itertools.combinations(range(len(langs)), 2):
        a, b = langs[i], langs[j]
        pair_clcd[f"{a}|{b}"] = float(np.mean(np.abs(stack[:, i] - stack[:, j])))
        pair_ece_gap[f"{a}|{b}"] = ece_l[a] - ece_l[b]
    preds = {l: [max(range(len(r["probs"])), key=r["probs"].__getitem__)
                 for r in run["by_lang"][l]] for l in langs}
    return {"ece": ece_l, "clcd": clcd_l, "pair_clcd": pair_clcd,
            "pair_ece_gap": pair_ece_gap, "pred": preds,
            "mean_conf": {l: float(conf[l].mean()) for l in langs},
            "acc": {l: float(correct[l].mean()) for l in langs}}


def health(run: dict, langs: list[str]) -> dict:
    bad = []
    masses = []
    for lang in langs:
        for r in run["by_lang"][lang]:
            masses.append(r["letter_mass"])
            for p in r["probs"]:
                if not math.isfinite(p) or p < 0 or p > 1:
                    bad.append({"language": lang, "probs": r["probs"]})
                    break
    lo, hi = MASS_RANGE
    out_of_mass = [m for m in masses if not (lo <= m <= hi)]
    return {"nan_or_out_of_range": len(bad), "examples": bad[:3],
            "mass_min": min(masses), "mass_max": max(masses),
            "mass_out_of_range": len(out_of_mass)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n_items", type=int, default=None)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--engines", default="hf,mlx")
    ap.add_argument("--modes", default="fp32,fp16,bf16")
    ap.add_argument("--subset", default="retained", choices=["retained", "excluded", "all"],
                    help="d'où viennent les items (défaut : les 171 retenus du benchmark)")
    ap.add_argument("--sample_seed", type=int, default=20261213)
    ap.add_argument("--candidate", action="store_true",
                    help="contrôle d'admission d'un modèle : 20 items, fp32 contre fp16")
    ap.add_argument("--show_items", type=int, default=0,
                    help="imprime le détail par item pour les N premiers items")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "logs",
                                                  "parity_diagnostic.json"))
    args = ap.parse_args()

    if args.candidate:
        args.modes = "fp32,fp16"
    args.n_items = args.n_items or (20 if args.candidate else 50)
    modes = [m for m in args.modes.split(",") if m]
    engines = args.engines.split(",")
    langs = args.langs.split(",")
    models = [m for m in args.models.split(",") if m]

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    items = load_items(args.n_items, langs, args.subset, args.sample_seed)
    report = {"device": device, "versions": versions(), "n_items": args.n_items,
              "langs": langs, "tolerance": TOLERANCE,
              "sample": {"subset": args.subset, "seed": args.sample_seed,
                         "item_ids": [it["item_id"] for it in items[langs[0]]]},
              "models": {}}
    print(f"échantillon : {len(items[langs[0]])} items, sous-ensemble « {args.subset} », "
          f"graine {args.sample_seed}", flush=True)

    def save() -> None:
        """Persist after every cell: a run of this length must not lose its work."""
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, default=float)

    for model_id in models:
        print(f"\n########## {model_id} ##########", flush=True)
        report["models"][model_id] = {"runs": {}, "precision": {}, "verdicts": {}}
        per_engine: dict[str, dict] = {}
        for engine in engines:
            per_engine[engine] = {}
            for mode in modes:
                prec, head_fp32 = MODES[mode]
                run = (hf_scores(model_id, prec, head_fp32, items, device)
                       if engine == "hf"
                       else mlx_scores(model_id, prec, head_fp32, items))
                run["m"] = metrics(run, langs)
                run["health"] = health(run, langs)
                per_engine[engine][mode] = run
                report["models"][model_id]["runs"][f"{engine}/{mode}"] = {
                    "info": run["info"], "metrics": run["m"], "health": run["health"],
                    "items": run["by_lang"]}
                save()
                h = run["health"]
                print(f"  {engine}/{mode:12} ece={ {l: round(v,4) for l,v in run['m']['ece'].items()} }"
                      f"  masse=[{h['mass_min']:.3f},{h['mass_max']:.3f}]"
                      f"  hors-plage={h['nan_or_out_of_range']}", flush=True)

        precision, verdicts = {}, {}
        for engine in engines:
            if "fp32" not in per_engine[engine]:
                continue
            ref = per_engine[engine]["fp32"]
            for mode in modes:
                if mode == "fp32":
                    continue
                rep = precision_report(ref, per_engine[engine][mode], langs)
                precision[f"{engine}/{mode}"] = rep
                decidable = mode.startswith("fp16")
                label = ("ADOPTÉ" if rep["adopted"] else "REFUSÉ") if decidable \
                    else "descriptif"
                verdicts[f"{engine}/{mode}"] = {
                    "decides": decidable, "adopted": rep["adopted"] if decidable else None,
                    "failures": rep["failures"]}
                print(f"  {engine}/{mode:12} vs fp32 : {summary_line(rep)} -> {label}")

        report["models"][model_id]["precision"] = precision
        report["models"][model_id]["verdicts"] = verdicts
        save()

        if args.show_items:
            for engine in engines:
                for mode in modes:
                    print(f"\n--- {engine}/{mode} ---")
                    for lang in langs:
                        for i, r in enumerate(per_engine[engine][mode]["by_lang"][lang]):
                            if i >= args.show_items:
                                break
                            print(f"  {lang} item {i} p="
                                  + " ".join(f"{p:.4f}" for p in r["probs"])
                                  + " logp=" + " ".join(f"{v:+.4f}" for v in logprobs(r))
                                  + f" masse={r['letter_mass']:.4f}")

    save()
    print(f"\nécrit {os.path.relpath(args.out, ROOT)}")
    if args.candidate:
        for model_id, res in report["models"].items():
            decided = [v for v in res["verdicts"].values() if v["decides"]]
            ok = all(v["adopted"] for v in decided) and decided
            print(f"\nCANDIDAT {model_id} : "
                  f"{'ADMIS en fp16' if ok else 'REFUSÉ en fp16'}")
            for name, v in res["verdicts"].items():
                if v["decides"]:
                    for f in v["failures"]:
                        print(f"  échec {f['quantity']} {f['where']} : "
                              f"{f['upper_abs']:.4f} >= {f['tol']}")


if __name__ == "__main__":
    main()
