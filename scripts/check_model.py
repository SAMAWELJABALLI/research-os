"""Contrôle préalable d'un modèle : commit, lettres, jeton de début. Aucun résultat.

    uv run --no-sync python scripts/check_model.py utter-project/EuroLLM-1.7B-Instruct

Avec --next, charge le modèle et montre les jetons les plus probables après le prompt
d'un item du pilote : c'est le diagnostic à lire quand la masse des options est basse.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.inference.letters import letter_token_ids  # noqa: E402
from src.inference.mlx_backend import snapshot  # noqa: E402
from src.inference.prompts import build_prompt  # noqa: E402


def show_next(path: str, prompt: str) -> None:
    import mlx.core as mx
    from mlx_lm import load

    from src.inference.mlx_backend import to_fp32

    model, tok = load(path)
    to_fp32(model)
    logits = model(mx.array([tok.encode(prompt)]))[0, -1]
    p = mx.softmax(logits)
    for i in mx.argsort(-p)[:8].tolist():
        print(f"  {i:7d} {tok.convert_ids_to_tokens(i)!r:16} {float(p[i]):.4f}")


def main() -> None:
    from transformers import AutoTokenizer

    path, commit = snapshot(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(path)
    item = json.loads(open(os.path.join(ROOT, "data", "pilot", "pilot.jsonl"),
                           encoding="utf-8").readline())
    prompt = build_prompt(tok, item["passage"], item["question"], item["options"])
    ids = tok.encode(prompt)
    print("modèle      :", sys.argv[1])
    print("commit      :", commit)
    letters = letter_token_ids(tok, 5, [prompt])
    print("lettres A-E :", letters, tok.convert_ids_to_tokens(letters))
    print("début       :", repr(tok.decode(ids[:4])))
    print("fin         :", repr(prompt[-40:]))
    double = tok.bos_token_id is not None and ids[:2] == [tok.bos_token_id] * 2
    print("jeton de début doublé :", "OUI — À CORRIGER" if double else "non")
    if "--next" in sys.argv:
        show_next(path, prompt)
    sys.exit(1 if double else 0)


if __name__ == "__main__":
    main()
