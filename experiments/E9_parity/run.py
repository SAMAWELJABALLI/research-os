"""E9 — why do the two engines disagree, and how much does precision matter?

The parity test failed at 1e-2. This script answers the question that decides what
to do about it, in the order that separates a bug from a precision effect:

  same precision, two engines  -> if they agree to <1e-4, the code is right
  each engine bf16 vs its fp32 -> noise floor of that engine
  bf16 + fp32 head vs fp32     -> does upcasting the last position recover precision?

Five modes per engine:

  fp32          reference
  bf16          weights and logits in bf16
  bf16_head32   weights in bf16, final hidden state and output head in fp32
  fp16          weights and logits in fp16 (10 mantissa bits against 8 for bf16)
  fp16_head32   fp16 weights, fp32 head

In bf16 the logits are rounded on a grid whose step is ~0.06 at magnitude 20, which
merges options whose logits differ by less than that. Those are exactly the items
where the model hesitates, and calibration is measured on them.

Models are loaded one at a time and freed before the next.

    uv sync --extra mlx --extra transformers
    uv run python experiments/E9_parity/run.py --model_id Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.inference.prompts import build_prompt  # noqa: E402

ITEM_FILE = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")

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


def load_items(n: int, lang: str) -> list[dict]:
    items = [json.loads(line) for line in open(ITEM_FILE, encoding="utf-8")][:n]
    out = []
    for it in items:
        L = it["langs"][lang]
        out.append({"item_id": it["item_id"], "passage": L["passage"],
                    "question": L["question"], "options": list(L["options"]),
                    "gold_index": it["gold_index"]})
    return out


def hf_scores(model_id: str, dtype_name: str, head_fp32: bool, items: list[dict],
              device: str) -> dict:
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
    rows = []
    for it in items:
        prompt = build_prompt(tok, it["passage"], it["question"], it["options"])
        rows.append(score_options(model, tok, prompt, len(it["options"]), head=head))
    del model, head
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return {"info": info, "rows": rows}


def mlx_scores(model_id: str, precision: str, head_fp32: bool, items: list[dict]) -> dict:
    import mlx.core as mx

    from src.inference import mlx_backend

    model, tok = mlx_backend.load(model_id)
    loaded = mlx_backend.param_dtypes(model)
    mlx_dtype = {"float32": mx.float32, "bfloat16": mx.bfloat16,
                 "float16": mx.float16}[precision]
    mlx_backend.to_dtype(model, mlx_dtype)
    head = mlx_backend.head_fp32_weight(model) if head_fp32 else None
    info = {"engine": "mlx", "precision": precision,
            "head": "float32" if head_fp32 else "model",
            "device": str(mx.default_device()),
            "param_dtypes_on_load": loaded,
            "param_dtypes_after": mlx_backend.param_dtypes(model)}
    rows = []
    for it in items:
        prompt = build_prompt(tok, it["passage"], it["question"], it["options"])
        rows.append(mlx_backend.score_batch(model, tok, [prompt], len(it["options"]),
                                            head=head)[0])
    del model, head
    gc.collect()
    mx.clear_cache()
    return {"info": info, "rows": rows}


def logprobs(row: dict) -> list[float]:
    m = max(row["letter_logits"])
    z = m + math.log(sum(math.exp(v - m) for v in row["letter_logits"]))
    return [v - z for v in row["letter_logits"]]


def max_delta(a: dict, b: dict) -> tuple[float, int, list[float]]:
    per_item, worst, where = [], 0.0, -1
    for i, (x, y) in enumerate(zip(a["rows"], b["rows"])):
        d = max(abs(u - v) for u, v in zip(x["probs"], y["probs"]))
        per_item.append(d)
        if d > worst:
            worst, where = d, i
    return worst, where, per_item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--n_items", type=int, default=5)
    ap.add_argument("--lang", default="eng_Latn")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--engines", default="hf,mlx")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "logs",
                                                  "parity_diagnostic.json"))
    args = ap.parse_args()

    items = load_items(args.n_items, args.lang)
    engines = args.engines.split(",")

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    runs: dict[str, dict] = {}
    for engine in engines:
        for mode, (prec, head_fp32) in MODES.items():
            name = f"{engine}_{mode}"
            runs[name] = (hf_scores(args.model_id, prec, head_fp32, items, device)
                          if engine == "hf"
                          else mlx_scores(args.model_id, prec, head_fp32, items))
            print(f"  {name} fait", flush=True)

    print("\n=== moteurs, précisions et têtes réellement chargés ===")
    for name, r in runs.items():
        print(f"  {name:16} {r['info']}")

    print("\n=== probabilités et log-probabilités des options ===")
    for i, it in enumerate(items):
        print(f"\nitem {i} ({it['item_id']}) — or = {it['gold_index']}")
        for name, r in runs.items():
            row = r["rows"][i]
            argmax = max(range(len(row["probs"])), key=row["probs"].__getitem__)
            print(f"  {name:16} p=" + " ".join(f"{p:.4f}" for p in row["probs"])
                  + "  logp=" + " ".join(f"{v:+.4f}" for v in logprobs(row))
                  + f"  argmax={argmax}  masse={row['letter_mass']:.4f}")

    print("\n=== écarts maximaux par rapport à fp32, même moteur ===")
    summary = {}
    for engine in engines:
        ref = f"{engine}_fp32"
        for mode in MODES:
            name = f"{engine}_{mode}"
            if name == ref or name not in runs or ref not in runs:
                continue
            worst, where, per_item = max_delta(runs[name], runs[ref])
            summary[f"{name}_vs_{ref}"] = {"max": worst, "worst_item": where,
                                           "per_item": per_item}
            print(f"  {engine} {mode:12} vs fp32 : {worst:.2e}  (item {where})  "
                  + " ".join(f"{d:.1e}" for d in per_item))

    if "hf_fp32" in runs and "mlx_fp32" in runs:
        worst, where, per_item = max_delta(runs["mlx_fp32"], runs["hf_fp32"])
        summary["mlx_fp32_vs_hf_fp32"] = {"max": worst, "worst_item": where,
                                          "per_item": per_item}
        print(f"  mlx fp32 vs hf fp32 (bug)   : {worst:.2e}  (item {where})  "
              + " ".join(f"{d:.1e}" for d in per_item))
    for mode in MODES:
        a, b = f"mlx_{mode}", f"hf_{mode}"
        if a in runs and b in runs:
            worst, where, per_item = max_delta(runs[a], runs[b])
            summary[f"{a}_vs_{b}"] = {"max": worst, "worst_item": where,
                                      "per_item": per_item}
            print(f"  mlx {mode:12} vs hf {mode:12}: {worst:.2e}  (item {where})  "
                  + " ".join(f"{d:.1e}" for d in per_item))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model_id": args.model_id, "device": device,
                   "versions": versions(), "lang": args.lang,
                   "items": items, "runs": runs, "deltas": summary}, f, indent=1)
    print(f"\nécrit {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
