"""Both backends must measure the same thing.

MLX and transformers are two engines computing the same quantity: the softmax over
the option-letter logits. If they disagree, the paper's numbers depend on which
engine produced them, which would be a silent and fatal defect.

Tolerance. 1e-2 absolute on each option probability, and the same argmax on every
item. Justification: every calibration metric reported (ECE, adaptive ECE, CLCD)
bins probabilities at 0.1 resolution or coarser, so a 1e-2 discrepancy is an order
of magnitude below the resolution of anything we report. A tighter tolerance would
test bf16 rounding noise, not a backend difference.

Runs only where both engines are installed: `uv sync --extra mlx --extra transformers`.
Override the model with PARITY_MODEL=<hf id>.
"""
from __future__ import annotations

import json
import os

import pytest

torch = pytest.importorskip("torch", reason="transformers backend absent")
mx = pytest.importorskip("mlx.core", reason="MLX absent (macOS only)")

import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.inference import mlx_backend  # noqa: E402
from src.inference.prompts import build_prompt  # noqa: E402
from src.inference.scoring import score_options  # noqa: E402

MODEL = os.environ.get("PARITY_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
N_ITEMS = 5
TOL = 1e-2


def _items():
    path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    if not os.path.exists(path):
        pytest.skip("data/processed absent : lancer data/prepare_belebele.py")
    items = [json.loads(line) for line in open(path, encoding="utf-8")][:N_ITEMS]
    return [it["langs"]["eng_Latn"] | {"gold_index": it["gold_index"]} for it in items]


def test_mlx_and_transformers_agree():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(MODEL)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", low_cpu_mem_usage=True)
    hf_model.eval()

    mx_model, mx_tok = mlx_backend.load(MODEL)
    mlx_backend.to_bf16(mx_model)

    worst, mismatches = 0.0, 0
    for i, item in enumerate(_items()):
        options = list(item["options"])
        prompt_hf = build_prompt(hf_tok, item["passage"], item["question"], options)
        prompt_mx = build_prompt(mx_tok, item["passage"], item["question"], options)
        assert prompt_hf == prompt_mx, "les deux tokenizers ne produisent pas le même prompt"

        a = score_options(hf_model, hf_tok, prompt_hf, len(options))["probs"]
        b = mlx_backend.score_batch(mx_model, mx_tok, [prompt_mx], len(options))[0]["probs"]

        delta = max(abs(x - y) for x, y in zip(a, b))
        worst = max(worst, delta)
        same_argmax = a.index(max(a)) == b.index(max(b))
        mismatches += int(not same_argmax)
        print(f"  item {i}: max|dp|={delta:.2e} argmax {'ok' if same_argmax else 'DIFFÉRENT'}")

    print(f"écart maximal sur {N_ITEMS} items : {worst:.2e} (tolérance {TOL:.0e})")
    assert worst <= TOL, f"les backends divergent de {worst:.2e} > {TOL:.0e}"
    assert mismatches == 0, f"{mismatches} item(s) avec argmax différent"
