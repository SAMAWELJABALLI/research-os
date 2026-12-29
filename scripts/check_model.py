"""Contrôle préalable d'un modèle : commit, lettres, jeton de début. Aucun résultat.

    uv run --no-sync python scripts/check_model.py utter-project/EuroLLM-1.7B-Instruct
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
    print("lettres A-E :", letter_token_ids(tok, 5))
    print("début       :", repr(tok.decode(ids[:4])))
    print("fin         :", repr(prompt[-40:]))
    double = tok.bos_token_id is not None and ids[:2] == [tok.bos_token_id] * 2
    print("jeton de début doublé :", "OUI — À CORRIGER" if double else "non")
    sys.exit(1 if double else 0)


if __name__ == "__main__":
    main()
