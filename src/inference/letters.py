"""Option letters to token ids.

Separate from the scoring modules so both backends (transformers and MLX) share
one definition of which token each answer option maps to. A backend that picked a
different token would silently measure a different quantity.
"""
from __future__ import annotations

from .prompts import LETTERS


def letter_token_ids(tokenizer, n_options: int) -> list[int]:
    ids = []
    for letter in LETTERS[:n_options]:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"letter {letter!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids
