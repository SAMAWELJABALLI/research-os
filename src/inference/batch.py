"""Batched, length-sorted scoring.

CPU inference is dominated by matrix multiplications whose efficiency improves with
batch size. Prompts are sorted by token length and padded left, so padding waste is
small and the last position always corresponds to the real final token.
"""
from __future__ import annotations

import torch

from .batching import make_batches  # noqa: F401
from .letters import letter_token_ids
from .scoring import _on_device


@torch.inference_mode()
def score_batch(model, tokenizer, prompts: list[str], n_options: int,
                head=None) -> list[dict]:
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = _on_device(tokenizer(prompts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=2048), model)
        if head is None:
            logits = model(**enc).logits[:, -1, :].float()
        else:
            base = getattr(model, "model", None)
            if base is None:
                raise ValueError("modèle sans attribut .model : utiliser --head model")
            w, bias = head
            h = base(**enc, use_cache=False).last_hidden_state[:, -1, :]
            logits = h.to(torch.float32) @ w.T
            if bias is not None:
                logits = logits + bias
    finally:
        tokenizer.padding_side = old_side
    ids = letter_token_ids(tokenizer, n_options, prompts)
    letter_logits = logits[:, ids]
    probs = torch.softmax(letter_logits, dim=-1)
    total = torch.logsumexp(logits, dim=-1, keepdim=True)
    mass = torch.exp(torch.logsumexp(letter_logits, dim=-1, keepdim=True) - total)
    lengths = enc["attention_mask"].sum(dim=1)
    rows = []
    for i in range(len(prompts)):
        rows.append({
            "probs": [float(x) for x in probs[i]],
            "letter_logits": [float(x) for x in letter_logits[i]],
            "letter_mass": float(mass[i, 0]),
            "n_tokens": int(lengths[i]),
        })
    return rows

