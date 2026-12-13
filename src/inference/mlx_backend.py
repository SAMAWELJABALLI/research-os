"""MLX backend: bfloat16, one prompt at a time, no quantisation.

Quantisation is deliberately absent. The study measures calibration — whether a
predicted probability matches an observed frequency — so changing the weights to
4 bits changes exactly the quantity under study. `tests/test_backend_parity.py`
checks that this backend and the transformers one produce the same probabilities.

No padding: prompts are scored one at a time. A batched implementation would need
an attention mask for the left-padded positions, and a mask that is subtly wrong
corrupts every number in the run while looking perfectly healthy. Batching is a
throughput optimisation, and throughput is what the pilot measures.

Peak memory is read from MLX itself (`mx.get_peak_memory`), not estimated.
"""
from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from .letters import letter_token_ids

MAX_LEN = 2048


def _metal(fn_name: str, fallback):
    """mx.get_peak_memory moved out of mx.metal in recent releases."""
    fn = getattr(mx, fn_name, None)
    if fn is None:
        metal = getattr(mx, "metal", None)
        fn = getattr(metal, fn_name, None) if metal is not None else None
    return fn if fn is not None else fallback


def load(model_id: str):
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(model_id)
    return model, tokenizer


def to_bf16(model):
    """Convert every float parameter to bfloat16 and verify it took."""
    floaty = (mx.float32, mx.float16)
    model.update(tree_map(lambda p: p.astype(mx.bfloat16)
                          if getattr(p, "dtype", None) in floaty else p,
                          model.parameters()))
    mx.eval(model.parameters())
    wrong = {str(p.dtype) for _, p in tree_flatten(model.parameters())
             if getattr(p, "dtype", None) in (mx.float32, mx.float16)}
    if wrong:
        raise RuntimeError(f"poids restés hors bfloat16 : {wrong}")
    return model


def reset_peak() -> None:
    fn = _metal("reset_peak_memory", None)
    if fn is not None:
        fn()


def peak_gb() -> float | None:
    fn = _metal("get_peak_memory", None)
    return round(fn() / 1e9, 2) if fn is not None else None


def score_batch(model, tokenizer, prompts: list[str], n_options: int) -> list[dict]:
    """Same contract as src.inference.batch.score_batch, one prompt at a time."""
    ids = letter_token_ids(tokenizer, n_options)
    letter_idx = mx.array(ids)
    rows = []
    for prompt in prompts:
        toks = tokenizer.encode(prompt)[-MAX_LEN:]
        logits = model(mx.array([toks]))[0, -1, :].astype(mx.float32)
        letter_logits = logits[letter_idx]
        probs = mx.softmax(letter_logits)
        mass = mx.exp(mx.logsumexp(letter_logits) - mx.logsumexp(logits))
        mx.eval(probs, mass)
        rows.append({
            "probs": [float(p) for p in probs.tolist()],
            "letter_logits": [float(v) for v in letter_logits.tolist()],
            "letter_mass": float(mass),
            "n_tokens": len(toks),
        })
    return rows
