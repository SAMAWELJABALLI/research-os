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

import re

import torch

from .letters import letter_token_ids  # noqa: F401  (réexporté pour les appelants)


def _on_device(enc, model):
    """Encodings must follow the model: a CPU tensor into an MPS model raises."""
    dev = getattr(model, "device", None)
    return enc if dev is None else {k: v.to(dev) for k, v in enc.items()}


def head_fp32_weight(model):
    """Copy of the output head in float32, for scoring the last position exactly.

    In bf16 the logits are rounded on a grid whose step is about 0.06 at magnitude
    20, which merges options whose logits differ by less than that — and those are
    precisely the items where the model hesitates. Upcasting only the final hidden
    state and the head restores the comparison at the cost of one matrix-vector
    product and one fp32 copy of the head.
    """
    import torch

    head = model.get_output_embeddings()
    if head is None:
        raise ValueError("modèle sans tête de sortie : utiliser --head model")
    # copy=True : quand les embeddings sont liés, lm_head.weight EST
    # embed_tokens.weight. Sans copie, un tenseur déjà en fp32 serait partagé et
    # une écriture ultérieure corromprait le modèle.
    w = head.weight.detach().to(dtype=torch.float32, copy=True)
    if w.data_ptr() == head.weight.data_ptr():
        raise RuntimeError("la copie fp32 partage le stockage des poids du modèle")
    bias = (head.bias.detach().to(dtype=torch.float32, copy=True)
            if head.bias is not None else None)
    return w, bias


def _last_logits(model, enc, head=None):
    import torch

    if head is None:
        return model(**enc).logits[0, -1].float()
    base = getattr(model, "model", None)
    if base is None:
        raise ValueError("modèle sans attribut .model : utiliser --head model")
    h = base(**enc, use_cache=False).last_hidden_state[:, -1, :]
    w, bias = head
    w = w.to(h.device)
    bias = bias.to(h.device) if bias is not None else None
    logits = h.to(torch.float32) @ w.T
    if bias is not None:
        logits = logits + bias
    return logits[0]


@torch.inference_mode()
def score_options(model, tokenizer, prompt: str, n_options: int, head=None) -> dict:
    ids = letter_token_ids(tokenizer, n_options, [prompt])
    enc = _on_device(tokenizer(prompt, return_tensors="pt", truncation=True,
                               max_length=2048), model)
    logits = _last_logits(model, enc, head)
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
        enc = _on_device(tokenizer(full, return_tensors="pt", truncation=True,
                                   max_length=2048), model)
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


# Motifs explicites, dans l'ordre de priorité. Pas de recherche libre d'une lettre
# isolée dans la réponse : « the answer is B » contient un A, un B et un E.
_ANSWER_PATTERNS = [
    ("answer_label", re.compile(r"(?im)^\s*answer\s*[:\-]\s*\(?([A-E])\)?(?![A-Za-z])")),
    ("letter_line", re.compile(r"(?m)^\s*\(?([A-E])\)?\s*[.):]?\s*$")),
    ("letter_paren", re.compile(r"(?m)^\s*\(?([A-E])\)\s*[.):]?")),
    ("answer_is", re.compile(
        r"(?i)\b(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*\(?([A-E])\)?(?![A-Za-z])")),
    ("option_is", re.compile(r"(?i)\b(?:option|choice)\s*\(?([A-E])\)?(?![A-Za-z])")),
]
_CONFIDENCE_PATTERNS = [
    re.compile(r"(?i)confidence\s*[:\-]?\s*(\d{1,3})\s*%"),
    re.compile(r"(\d{1,3})\s*%"),
]


def extract_verbalized(text: str) -> dict:
    """Lit une réponse libre avec des motifs explicites.

    Renvoie la lettre du premier motif qui s'applique (ordre de priorité ci-dessus),
    le pourcentage, le nom du motif retenu, et un drapeau d'ambiguïté quand deux
    motifs donnent des lettres différentes. Aucune lettre n'est devinée : sans motif,
    ``letter`` vaut None et l'item compte comme un échec de format.
    """
    letter = None
    pattern = None
    seen = set()
    for name, rx in _ANSWER_PATTERNS:
        m = rx.search(text)
        if m:
            seen.add(m.group(1))
            if letter is None:
                letter, pattern = m.group(1), name

    conf = None
    for rx in _CONFIDENCE_PATTERNS:
        m = rx.search(text)
        if m:
            conf = max(0, min(100, int(m.group(1))))
            break

    return {"letter": letter, "confidence_pct": conf, "pattern": pattern,
            "ambiguous": len(seen) > 1, "letters_seen": sorted(seen)}
