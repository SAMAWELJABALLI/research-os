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


def snapshot(model_id: str, revision: str | None = None) -> tuple[str, str]:
    """Local path and commit hash of the weights: the cache folder is the commit."""
    import os

    from huggingface_hub import snapshot_download

    path = snapshot_download(model_id, revision=revision, allow_patterns=[
        "*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    return path, os.path.basename(path)


def load(model_id: str, revision: str | None = None):
    from mlx_lm import load as mlx_load

    model, tokenizer = mlx_load(snapshot(model_id, revision)[0])
    return model, tokenizer


FLOATS = (mx.float32, mx.float16, mx.bfloat16)


def param_dtypes(model) -> dict[str, int]:
    """Count parameters by dtype, to check what was actually loaded."""
    counts: dict[str, int] = {}
    for _, p in tree_flatten(model.parameters()):
        if getattr(p, "dtype", None) in FLOATS:
            counts[str(p.dtype)] = counts.get(str(p.dtype), 0) + 1
    return counts


def to_dtype(model, dtype):
    """Cast every floating parameter and verify the cast took."""
    model.update(tree_map(lambda p: p.astype(dtype)
                          if getattr(p, "dtype", None) in FLOATS else p,
                          model.parameters()))
    mx.eval(model.parameters())
    wrong = {str(p.dtype) for _, p in tree_flatten(model.parameters())
             if getattr(p, "dtype", None) in FLOATS and p.dtype != dtype}
    if wrong:
        raise RuntimeError(f"poids restés hors {dtype} : {wrong}")
    return model


def to_bf16(model):
    return to_dtype(model, mx.bfloat16)


def to_fp32(model):
    return to_dtype(model, mx.float32)


def reset_peak() -> None:
    fn = _metal("reset_peak_memory", None)
    if fn is not None:
        fn()


def peak_gb() -> float | None:
    fn = _metal("get_peak_memory", None)
    return round(fn() / 1e9, 2) if fn is not None else None


def head_fp32_weight(model):
    """fp32 copy of the output head; see src.inference.scoring.head_fp32_weight.

    Tied models have no `lm_head`: mlx_lm computes the logits with
    `model.model.embed_tokens.as_linear`, so the head weight is the embedding
    matrix. Qwen2.5-0.5B and 1.5B are tied, and so are most small models.
    """
    head = getattr(model, "lm_head", None)
    if head is not None:
        return head.weight.astype(mx.float32), getattr(head, "bias", None)
    emb = getattr(getattr(model, "model", None), "embed_tokens", None)
    if emb is None:
        raise ValueError("ni lm_head ni embed_tokens : utiliser --head model")
    return emb.weight.astype(mx.float32), None


def _last_logits(model, toks, head):
    if head is None:
        return model(mx.array([toks]))[0, -1, :].astype(mx.float32)
    base = getattr(model, "model", None)
    if base is None:
        raise ValueError("modèle sans attribut .model : utiliser --head model")
    h = base(mx.array([toks]))[:, -1, :].astype(mx.float32)
    w, bias = head
    logits = h @ w.T
    if bias is not None:
        logits = logits + bias.astype(mx.float32)
    return logits[0]


def score_batch(model, tokenizer, prompts: list[str], n_options: int,
                head=None) -> list[dict]:
    """Same contract as src.inference.batch.score_batch, one prompt at a time."""
    ids = letter_token_ids(tokenizer, n_options, prompts)
    letter_idx = mx.array(ids)
    rows = []
    for prompt in prompts:
        toks = tokenizer.encode(prompt)[-MAX_LEN:]
        logits = _last_logits(model, toks, head)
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
