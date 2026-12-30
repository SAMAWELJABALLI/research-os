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

import gc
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
from src.inference.run import MASS_ABORT  # noqa: E402
from src.inference.scoring import score_options  # noqa: E402

MODEL = os.environ.get("PARITY_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
N_ITEMS = 5


def _items():
    path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    if not os.path.exists(path):
        pytest.skip("data/processed absent : lancer data/prepare_belebele.py")
    items = [json.loads(line) for line in open(path, encoding="utf-8")][:N_ITEMS]
    return [it["langs"]["eng_Latn"] | {"gold_index": it["gold_index"]} for it in items]


def _score_hf(precision: str) -> tuple[list[str], list[dict]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[precision]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True).eval()
    prompts = [build_prompt(tok, it["passage"], it["question"], list(it["options"]))
               for it in _items()]
    return prompts, [score_options(model, tok, p, 4) for p in prompts]


def _score_mlx(precision: str) -> tuple[list[str], list[dict]]:
    model, tok = mlx_backend.load(MODEL)
    mlx_backend.to_dtype(model, mx.float32 if precision == "float32" else mx.bfloat16)
    prompts = [build_prompt(tok, it["passage"], it["question"], list(it["options"]))
               for it in _items()]
    return prompts, mlx_backend.score_batch(model, tok, prompts, 4)


def _compare(precision: str) -> tuple[float, int]:
    # Un moteur à la fois : un 1,5B en fp32 pèse 6 Go, deux copies ne tiennent pas
    # confortablement dans 16 Go.
    p_hf, a_all = _score_hf(precision)
    gc.collect()
    p_mx, b_all = _score_mlx(precision)
    gc.collect()
    assert p_hf == p_mx, "les deux tokenizers ne produisent pas le même prompt"
    worst, mismatches, masses = 0.0, 0, []
    for i, (ra, rb) in enumerate(zip(a_all, b_all)):
        a, b = ra["probs"], rb["probs"]
        # Deux moteurs peuvent s'accorder sur les mauvais jetons : la masse le révèle.
        masses.append(min(ra["letter_mass"], rb["letter_mass"]))
        gap = max(abs(x - y) for x, y in zip(a, b))
        worst = max(worst, gap)
        mismatches += int(a.index(max(a)) != b.index(max(b)))
        print(f"  {precision} item {i}: max|dp|={gap:.2e} masse={masses[-1]:.3f}")
    assert min(masses) >= MASS_ABORT, f"masse des options effondrée : {min(masses):.3f}"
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
