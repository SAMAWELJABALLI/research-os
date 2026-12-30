"""Option letters to token ids.

Separate from the scoring modules so both backends (transformers and MLX) share
one definition of which token each answer option maps to. A backend that picked a
different token would silently measure a different quantity.

The ids are read in context: the token that follows the prompt when the letter is
appended to it. Encoding the letter alone is wrong for SentencePiece tokenizers,
which add a word-start marker: EuroLLM then gives '▁A' (581) while the model answers
with 'A' (119758). For Qwen2.5 both readings give the same ids (32 to 36).
"""
from __future__ import annotations

from .prompts import LETTERS


def letter_token_ids(tokenizer, n_options: int, prompts: list[str]) -> list[int]:
    """Ids shared by every prompt; raises if a letter is not one distinct token."""
    found = {tuple(_ids_after(tokenizer, n_options, p)) for p in prompts}
    if len(found) != 1:
        raise ValueError(f"letter tokens differ between prompts: {sorted(found)}")
    return list(found.pop())


def _ids_after(tokenizer, n_options: int, prompt: str) -> list[int]:
    base = list(tokenizer.encode(prompt))
    ids = []
    for letter in LETTERS[:n_options]:
        full = list(tokenizer.encode(prompt + letter))
        if len(full) != len(base) + 1 or full[:-1] != base:
            raise ValueError(f"letter {letter!r} is not a single token after the prompt: "
                             f"{full[-3:]} (prompt ends with {base[-2:]})")
        ids.append(full[-1])
    if len(set(ids)) != len(ids):
        raise ValueError(f"two letters share a token: {ids}")
    return ids
