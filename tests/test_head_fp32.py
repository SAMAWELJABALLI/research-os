"""The fp32 head must work on models with tied embeddings.

Qwen2.5-0.5B ties its output head to its input embeddings. In transformers the
head exists but shares its weight tensor with the embedding; in mlx_lm there is no
`lm_head` attribute at all and the logits are computed with
`embed_tokens.as_linear`. Both paths must give the same result as the model's own
head when nothing is cast, and neither may mutate the model's weights.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL = os.environ.get("HEAD_TEST_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _items(n: int = 3):
    path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    if not os.path.exists(path):
        pytest.skip("data/processed absent")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")][:n]
    return [r["langs"]["eng_Latn"] for r in rows]


def test_hf_tied_head_is_independent_and_exact():
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.inference.prompts import build_prompt
    from src.inference.scoring import head_fp32_weight, score_options

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

    assert model.config.tie_word_embeddings is True, "ce modèle doit être lié pour ce test"
    head = model.get_output_embeddings()
    assert head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()

    w, bias = head_fp32_weight(model)
    cfg = model.config
    assert w.shape == (cfg.vocab_size, cfg.hidden_size)
    assert w.data_ptr() != head.weight.data_ptr(), "la copie ne doit pas partager le stockage"
    assert w.dtype == torch.float32
    assert bias is None or bias.dtype == torch.float32

    # En fp32, court-circuiter la tête doit reproduire exactement le chemin normal.
    for item in _items():
        prompt = build_prompt(tok, item["passage"], item["question"], list(item["options"]))
        a = score_options(model, tok, prompt, len(item["options"]))["probs"]
        b = score_options(model, tok, prompt, len(item["options"]), head=(w, bias))["probs"]
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-5, (a, b)


def test_mlx_tied_head_matches_default_path():
    mx = pytest.importorskip("mlx.core", reason="MLX absent (macOS only)")
    from src.inference import mlx_backend
    from src.inference.prompts import build_prompt

    model, tok = mlx_backend.load(MODEL)
    mlx_backend.to_dtype(model, mx.float32)
    tied = getattr(model, "lm_head", None) is None
    print(f"lm_head absent (embeddings liés) : {tied}")

    head = mlx_backend.head_fp32_weight(model)
    w, bias = head
    assert bias is None
    assert w.shape[0] == model.args.vocab_size
    assert w.shape[1] == model.args.hidden_size

    for item in _items():
        prompt = build_prompt(tok, item["passage"], item["question"], list(item["options"]))
        a = mlx_backend.score_batch(model, tok, [prompt], len(item["options"]))[0]["probs"]
        b = mlx_backend.score_batch(model, tok, [prompt], len(item["options"]),
                                    head=head)[0]["probs"]
        assert max(abs(x - y) for x, y in zip(a, b)) < 1e-5, (a, b)
