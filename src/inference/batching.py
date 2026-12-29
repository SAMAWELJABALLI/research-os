"""Length-sorted batching, without a backend dependency."""
from __future__ import annotations


def make_batches(items: list[dict], tokenizer, batch_size: int) -> list[list[dict]]:
    """Sort by prompt token length, then chunk. Keeps per-batch lengths similar."""
    for it in items:
        # encode(), pas tokenizer(...) : le TokenizerWrapper de mlx_lm n'est pas appelable.
        it["_len"] = min(len(tokenizer.encode(it["prompt"])), 2048)
    ordered = sorted(items, key=lambda x: x["_len"])
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
