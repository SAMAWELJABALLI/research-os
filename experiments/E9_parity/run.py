"""E9 — why do the two engines disagree, and how much does precision matter?

The parity test failed at 1e-2. This script answers the question that decides what
to do about it, in the order that separates a bug from a precision effect:

  mlx fp32  vs  hf fp32   -> if they agree to <1e-4, the code is right
  hf  bf16  vs  hf  fp32  -> noise floor of the transformers engine alone
  mlx bf16  vs  mlx fp32  -> noise floor of the MLX engine alone
  mlx bf16  vs  hf  bf16  -> what the parity test measured

Models are loaded one at a time and freed before the next: four 0.5B models at once
would fit, but the same script on a 3B model would not.

    uv sync --extra mlx --extra transformers
    uv run python experiments/E9_parity/run.py --model_id Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.inference.prompts import build_prompt  # noqa: E402

ITEM_FILE = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")


def load_items(n: int, lang: str) -> list[dict]:
    items = [json.loads(line) for line in open(ITEM_FILE, encoding="utf-8")][:n]
    out = []
    for it in items:
        L = it["langs"][lang]
        out.append({"item_id": it["item_id"], "passage": L["passage"],
                    "question": L["question"], "options": list(L["options"]),
                    "gold_index": it["gold_index"]})
    return out


def hf_scores(model_id: str, dtype_name: str, items: list[dict], device: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.inference.scoring import score_options

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
    model.to(device).eval()
    param = next(model.parameters())
    info = {"engine": "hf", "precision": dtype_name, "device": str(param.device),
            "param_dtype": str(param.dtype)}
    rows = []
    for it in items:
        prompt = build_prompt(tok, it["passage"], it["question"], it["options"])
        rows.append(score_options(model, tok, prompt, len(it["options"])))
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return {"info": info, "rows": rows}


def mlx_scores(model_id: str, precision: str, items: list[dict]) -> dict:
    import mlx.core as mx

    from src.inference import mlx_backend

    model, tok = mlx_backend.load(model_id)
    loaded = mlx_backend.param_dtypes(model)
    mlx_backend.to_dtype(model, mx.float32 if precision == "float32" else mx.bfloat16)
    info = {"engine": "mlx", "precision": precision, "device": str(mx.default_device()),
            "param_dtypes_on_load": loaded,
            "param_dtypes_after": mlx_backend.param_dtypes(model)}
    rows = []
    for it in items:
        prompt = build_prompt(tok, it["passage"], it["question"], it["options"])
        rows.append(mlx_backend.score_batch(model, tok, [prompt], len(it["options"]))[0])
    del model
    gc.collect()
    mx.clear_cache()
    return {"info": info, "rows": rows}


def logprobs(row: dict) -> list[float]:
    m = max(row["letter_logits"])
    z = m + math.log(sum(math.exp(v - m) for v in row["letter_logits"]))
    return [v - z for v in row["letter_logits"]]


def max_delta(a: dict, b: dict) -> tuple[float, int]:
    worst, where = 0.0, -1
    for i, (x, y) in enumerate(zip(a["rows"], b["rows"])):
        d = max(abs(u - v) for u, v in zip(x["probs"], y["probs"]))
        if d > worst:
            worst, where = d, i
    return worst, where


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
    if "hf" in engines:
        for prec in ("float32", "bfloat16"):
            runs[f"hf_{prec}"] = hf_scores(args.model_id, prec, items, device)
    if "mlx" in engines:
        for prec in ("float32", "bfloat16"):
            runs[f"mlx_{prec}"] = mlx_scores(args.model_id, prec, items)

    print("\n=== moteurs et précisions réellement chargés ===")
    for name, r in runs.items():
        print(f"  {name:12} {r['info']}")

    print("\n=== probabilités et log-probabilités des options ===")
    for i, it in enumerate(items):
        print(f"\nitem {i} ({it['item_id']}) — or = {it['gold_index']}")
        for name, r in runs.items():
            row = r["rows"][i]
            lp = logprobs(row)
            argmax = max(range(len(row["probs"])), key=row["probs"].__getitem__)
            print(f"  {name:12} p=" + " ".join(f"{p:.4f}" for p in row["probs"])
                  + "  logp=" + " ".join(f"{v:+.4f}" for v in lp)
                  + f"  argmax={argmax}  masse={row['letter_mass']:.4f}")

    print("\n=== écarts maximaux (probabilité absolue) ===")
    pairs = [("mlx_float32", "hf_float32", "BUG ? même précision, deux moteurs"),
             ("hf_bfloat16", "hf_float32", "bruit bf16, moteur transformers"),
             ("mlx_bfloat16", "mlx_float32", "bruit bf16, moteur MLX"),
             ("mlx_bfloat16", "hf_bfloat16", "ce que le test de parité mesure")]
    summary = {}
    for a, b, label in pairs:
        if a in runs and b in runs:
            worst, where = max_delta(runs[a], runs[b])
            per_item = [max(abs(u - v) for u, v in zip(x["probs"], y["probs"]))
                        for x, y in zip(runs[a]["rows"], runs[b]["rows"])]
            summary[f"{a}_vs_{b}"] = {"max": worst, "worst_item": where,
                                      "per_item": per_item, "label": label}
            print(f"  {label:38} {worst:.2e}  (item {where})  "
                  + " ".join(f"{d:.1e}" for d in per_item))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"model_id": args.model_id, "device": device, "items": items,
                   "runs": runs, "deltas": summary}, f, indent=1)
    print(f"\nécrit {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
