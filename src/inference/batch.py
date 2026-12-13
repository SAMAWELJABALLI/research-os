"""Batched, length-sorted scoring.

CPU inference is dominated by matrix multiplications whose efficiency improves with
batch size. Prompts are sorted by token length and padded left, so padding waste is
small and the last position always corresponds to the real final token.
"""
from __future__ import annotations

import torch

from .batching import make_batches  # noqa: F401
from .letters import letter_token_ids


@torch.inference_mode()
def score_batch(model, tokenizer, prompts: list[str], n_options: int) -> list[dict]:
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                        max_length=2048)
        out = model(**enc)
        logits = out.logits[:, -1, :].float()
    finally:
        tokenizer.padding_side = old_side
    ids = letter_token_ids(tokenizer, n_options)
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

