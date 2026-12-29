"""make_batches doit marcher avec le TokenizerWrapper de mlx_lm, qui n'est pas appelable."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.batching import make_batches  # noqa: E402


class EncodeOnly:
    def encode(self, text):
        return text.split()


def test_make_batches_needs_only_encode():
    items = [{"prompt": "a " * n} for n in (5, 1, 3000, 2)]
    batches = make_batches(items, EncodeOnly(), 2)
    assert [[it["_len"] for it in b] for b in batches] == [[1, 2], [5, 2048]]
