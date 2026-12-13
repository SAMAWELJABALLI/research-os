"""Answer-option scoring: a single forward pass per item.

The confidence signal is the softmax over the next-token logits of the option
letters at the answer position. `letter_mass` records how much probability mass the
model places on the option letters at all; it is a diagnostic for whether the
next-token distribution can be read as a distribution over the options.

This module deliberately does not assume that the four/five letter probabilities
form a valid distribution over the *semantic* answer choices; the paper reports
`letter_mass` and a full-option-sequence scorer as a validity check.
"""
from __future__ import annotations

import torch

from .prompts import LETTERS


def letter_token_ids(tokenizer, n_options: int) -> list[int]:
    ids = []
    for letter in LETTERS[:n_options]:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"letter {letter!r} is not a single token: {enc}")
        ids.append(enc[0])
    return ids


@torch.inference_mode()
def score_options(model, tokenizer, prompt: str, n_options: int) -> dict:
    ids = letter_token_ids(tokenizer, n_options)
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    out = model(**enc)
    logits = out.logits[0, -1].float()
    letter_logits = logits[ids]
    probs = torch.softmax(letter_logits, dim=-1)
    total = torch.logsumexp(logits, dim=-1)
    return {
        "probs": [float(p) for p in probs],
        "letter_logits": [float(x) for x in letter_logits],
        "letter_mass": float(torch.exp(torch.logsumexp(letter_logits, dim=-1) - total)),
        "n_tokens": int(enc["input_ids"].shape[1]),
    }


@torch.inference_mode()
def score_option_texts(model, tokenizer, prompt: str, options: list[str]) -> dict:
    """Length-normalised sequence log-likelihood of each full option continuation.

    Used as a validity check on the letter-based scorer (four extra forward passes
    per item, therefore applied to a subset only).
    """
    scores, lengths = [], []
    for opt in options:
        full = prompt + " " + opt
        enc = tokenizer(full, return_tensors="pt", truncation=True, max_length=2048)
        prompt_len = tokenizer(prompt, return_tensors="pt")["input_ids"].shape[1]
        out = model(**enc)
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)
        tgt = enc["input_ids"][0]
        tok_lp = []
        for pos in range(max(prompt_len - 1, 0), len(tgt) - 1):
            tok_lp.append(float(logp[pos, tgt[pos + 1]]))
        scores.append(sum(tok_lp) / max(1, len(tok_lp)))
        lengths.append(len(tok_lp))
    probs = torch.softmax(torch.tensor(scores), dim=-1)
    return {"text_probs": [float(p) for p in probs], "text_scores": scores,
            "continuation_lengths": lengths}


def extract_verbalized(text: str) -> dict:
    """Parse 'X' and 'Confidence: N%' from a free-form response."""
    import re

    letter = None
    m = re.search(r"\b([A-E])\b", text.strip()[:80])
    if m:
        letter = m.group(1)
    conf = None
    m = re.search(r"(\d{1,3})\s*%", text)
    if m:
        conf = int(m.group(1))
    if conf is not None:
        conf = max(0, min(100, conf))
    return {"letter": letter, "confidence_pct": conf}
