"""Length-sorted batching, without a backend dependency."""
from __future__ import annotations


def make_batches(items: list[dict], tokenizer, batch_size: int) -> list[list[dict]]:
    """Sort by prompt token length, then chunk. Keeps per-batch lengths similar."""
    for it in items:
        it["_len"] = len(tokenizer(it["prompt"], truncation=True, max_length=2048)["input_ids"])
    ordered = sorted(items, key=lambda x: x["_len"])
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
