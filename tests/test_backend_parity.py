"""The two engines must compute the same quantity.

Two tests, with different jobs.

`test_fp32_engines_agree` is the bug detector: same weights, same prompt, same
precision, two independent implementations. Any disagreement above 1e-4 is a real
defect — a different letter token, a wrong position, a broken mask — not rounding.

`test_bf16_engines_agree` is expected to fail and is marked xfail. bf16 rounding
moves individual probabilities by up to 6 points on items where the model
hesitates; the two engines then disagree by the same order of magnitude. That is
documented, not fixed: experiments/E9_parity measures it, and
docs/06_critere_precision.md sets what would make fp16 acceptable.

Both need torch and MLX: `uv sync --extra mlx --extra transformers`.
Override the model with PARITY_MODEL=<hf id>.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

torch = pytest.importorskip("torch", reason="transformers backend absent")
mx = pytest.importorskip("mlx.core", reason="MLX absent (macOS only)")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.inference import mlx_backend  # noqa: E402
from src.inference.prompts import build_prompt  # noqa: E402
from src.inference.scoring import score_options  # noqa: E402

MODEL = os.environ.get("PARITY_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
N_ITEMS = 5


def _items():
    path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    if not os.path.exists(path):
        pytest.skip("data/processed absent : lancer data/prepare_belebele.py")
    items = [json.loads(line) for line in open(path, encoding="utf-8")][:N_ITEMS]
    return [it["langs"]["eng_Latn"] | {"gold_index": it["gold_index"]} for it in items]


def _pair(precision: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[precision]
    hf_tok = AutoTokenizer.from_pretrained(MODEL)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
    hf_model.eval()

    mx_model, mx_tok = mlx_backend.load(MODEL)
    mlx_backend.to_dtype(mx_model, mx.float32 if precision == "float32" else mx.bfloat16)
    return (hf_model, hf_tok), (mx_model, mx_tok)


def _compare(precision: str) -> tuple[float, int]:
    (hf_model, hf_tok), (mx_model, mx_tok) = _pair(precision)
    worst, mismatches = 0.0, 0
    for i, item in enumerate(_items()):
        options = list(item["options"])
        p_hf = build_prompt(hf_tok, item["passage"], item["question"], options)
        p_mx = build_prompt(mx_tok, item["passage"], item["question"], options)
        assert p_hf == p_mx, "les deux tokenizers ne produisent pas le même prompt"

        a = score_options(hf_model, hf_tok, p_hf, len(options))["probs"]
        b = mlx_backend.score_batch(mx_model, mx_tok, [p_mx], len(options))[0]["probs"]
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        mismatches += int(a.index(max(a)) != b.index(max(b)))
        print(f"  {precision} item {i}: max|dp|={max(abs(x - y) for x, y in zip(a, b)):.2e}")
    return worst, mismatches


def test_fp32_engines_agree():
    """The bug detector: 1e-4, no excuse."""
    worst, mismatches = _compare("float32")
    print(f"écart maximal fp32 sur {N_ITEMS} items : {worst:.2e} (tolérance 1e-04)")
    assert worst <= 1e-4, f"les moteurs divergent de {worst:.2e} en fp32 : bug, pas arrondi"
    assert mismatches == 0, f"{mismatches} item(s) avec argmax différent en fp32"


@pytest.mark.xfail(reason="bruit bf16 documenté dans E9 (jusqu'à 6 points sur les items incertains)")
def test_bf16_engines_agree():
    worst, mismatches = _compare("bfloat16")
    assert worst <= 1e-2, f"les moteurs divergent de {worst:.2e} en bf16"
    assert mismatches == 0
