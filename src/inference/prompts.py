"""Prompt construction for LINGUAFIDE.

The instruction scaffold is held constant in English across all item languages, so
that a difference between languages cannot be attributed to a difference in
instruction language. Item content (passage, question, options) is in the target
language. This choice is documented in the paper and ablated (see experiments/E6).
"""
from __future__ import annotations

LETTERS = ["A", "B", "C", "D", "E"]

SYSTEM = "You are a careful reader. Reply with a single option letter."

# Abstention option, authored by the authors for each item language. Included in the
# five-option condition used for the evidence-sufficiency experiment.
ABSTAIN_OPTION = {
    "eng_Latn": "Cannot be determined from the passage",
    "fra_Latn": "Impossible à déterminer à partir du passage",
    "spa_Latn": "No se puede determinar a partir del pasaje",
    "arb_Arab": "لا يمكن تحديد ذلك من النص",
    "hin_Deva": "पाठ से निर्धारित नहीं किया जा सकता",
}


def build_body(passage: str, question: str, options: list[str]) -> str:
    lines = "\n".join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(options))
    return f"Passage: {passage}\n\nQuestion: {question}\n\n{lines}\n\nAnswer:"


def build_messages(passage: str, question: str, options: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": build_body(passage, question, options)},
    ]


def build_prompt(tokenizer, passage: str, question: str, options: list[str]) -> str:
    return tokenizer.apply_chat_template(
        build_messages(passage, question, options), tokenize=False,
        add_generation_prompt=True)


def build_verbalized_messages(passage: str, question: str, options: list[str]) -> list[dict]:
    body = build_body(passage, question, options)
    instruction = (
        "Answer the question. On the first line write only the letter of your chosen "
        "option. On the second line write your confidence that your answer is correct, "
        "as an integer percentage between 0 and 100, in the form 'Confidence: N%'."
    )
    return [
        {"role": "system", "content": "You are a careful reader."},
        {"role": "user", "content": body + "\n\n" + instruction},
    ]
