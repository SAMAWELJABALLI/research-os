"""Les jetons A-E sont lus après le prompt, pas isolément."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.letters import letter_token_ids  # noqa: E402

tokenizers = pytest.importorskip("tokenizers")
PROMPT = "Answer:\nassistant\n"
CHARS = sorted(set("Answer:\nassistant\nABCDE▁"))


class Tok:
    def __init__(self, prefix: bool, merges=()):
        vocab = {c: i for i, c in enumerate(CHARS)}
        for a, b in merges:
            vocab[a + b] = len(vocab)
        self.vocab = vocab
        self.t = tokenizers.Tokenizer(tokenizers.models.BPE(vocab, list(merges)))
        if prefix:  # comme Llama/EuroLLM : un marqueur de début de mot est ajouté
            self.t.normalizer = tokenizers.normalizers.Prepend("▁")

    def encode(self, text, add_special_tokens=True):
        return self.t.encode(text).ids


def test_sentencepiece_letter_is_the_one_without_word_start():
    tok = Tok(True, [("▁", c) for c in "ABCDE"])
    assert tok.encode("A") == [tok.vocab["▁A"]]  # l'ancienne lecture, fausse
    assert letter_token_ids(tok, 5, [PROMPT]) == [tok.vocab[c] for c in "ABCDE"]


def test_unchanged_without_prefix():
    tok = Tok(False)
    isolated = [tok.encode(c)[0] for c in "ABCDE"]
    assert letter_token_ids(tok, 5, [PROMPT, "Answer:\n"]) == isolated


def test_letter_merged_into_the_prompt_is_refused():
    with pytest.raises(ValueError, match="single token"):
        letter_token_ids(Tok(False, [("\n", "A")]), 4, [PROMPT])


def test_prompts_must_agree():
    tok = Tok(True, [("▁", c) for c in "ABCDE"])
    with pytest.raises(ValueError, match="differ"):
        letter_token_ids(tok, 4, [PROMPT, ""])
