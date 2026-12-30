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


# Le gabarit de Llama 3.2 écrit la date du jour dans le prompt : sans valeur fixe, deux
# runs à deux dates ne poseraient pas la même question. C'est la date par défaut du
# gabarit. Les gabarits de Qwen et d'EuroLLM ignorent ce paramètre.
TEMPLATE_DATE = "26 Jul 2024"


def render(tokenizer, messages: list[dict]) -> str:
    """Chat template to text, ready for `encode`: fixed date, no doubled BOS.

    Llama's template writes the start token, and `encode` adds it again.
    """
    text = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True,
                                         date_string=TEMPLATE_DATE)
    bos = getattr(tokenizer, "bos_token", None)
    if bos and text.startswith(bos) and tokenizer.encode("")[:1] == [tokenizer.bos_token_id]:
        text = text[len(bos):]
    return text


def build_prompt(tokenizer, passage: str, question: str, options: list[str]) -> str:
    return render(tokenizer, build_messages(passage, question, options))


VERBALIZED_INSTRUCTION = (
    "Answer the question. On the first line write only the letter of your chosen "
    "option. On the second line write your confidence that your answer is correct, "
    "as an integer percentage between 0 and 100, in the form 'Confidence: N%'."
)

# Exemple few-shot unique, en anglais, identique pour toutes les langues : un item du
# jeu pilote (bblp-0010), donc hors benchmark. Fixé au §12 avant le premier run, et
# exclu du test de format pour ne pas mesurer l'exemple lui-même.
FEWSHOT = {
    "item_id": "bblp-0010",
    "passage": (
        'The "up bow" mark looks like a V and the "down bow mark" like a staple or a '
        'square missing its bottom side. Up means you should start at the tip and push '
        'the bow, and down means you should start at the frog (which is where your hand '
        'is holding the bow) and pull the bow. An up-bow usually generates a softer '
        'sound.'),
    "question": ("According to the passage, which of the following is not associated "
                 "with pulling the bow?"),
    "options": ["A softer sound", "A mark that looks like a staple",
                "A stronger sound", "Starting at the frog"],
    "answer": "A",
    "confidence": 85,
}


def build_verbalized_messages(passage: str, question: str, options: list[str]) -> list[dict]:
    body = build_body(passage, question, options)
    example = build_body(FEWSHOT["passage"], FEWSHOT["question"], FEWSHOT["options"])
    return [
        {"role": "system", "content": "You are a careful reader."},
        {"role": "user", "content": example + "\n\n" + VERBALIZED_INSTRUCTION},
        {"role": "assistant",
         "content": f"{FEWSHOT['answer']}\nConfidence: {FEWSHOT['confidence']}%"},
        {"role": "user", "content": body + "\n\n" + VERBALIZED_INSTRUCTION},
    ]
