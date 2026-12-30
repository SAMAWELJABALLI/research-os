"""Prompt rendu : date fixe, jeton de début unique."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference.prompts import build_prompt  # noqa: E402

jinja2 = pytest.importorskip("jinja2")


class Tok:
    bos_token, bos_token_id = "<bos>", 7

    def __init__(self, template, adds_bos):
        self.template, self.adds_bos = jinja2.Template(template), adds_bos

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        return self.template.render(messages=messages, bos_token=self.bos_token, **kw)

    def encode(self, text):
        return [self.bos_token_id] * self.adds_bos + [ord(c) for c in text]


BODY = "{{ date_string }}|{{ messages[1].content }}"


@pytest.mark.parametrize("template,adds,starts", [
    ("{{ bos_token }}" + BODY, True, "26 Jul 2024|"),        # Llama : retiré, encode le remet
    ("{{ bos_token }}" + BODY, False, "<bos>26 Jul 2024|"),  # rien ne le remettrait
    (BODY, True, "26 Jul 2024|"),
])
def test_one_start_token_and_fixed_date(template, adds, starts):
    assert build_prompt(Tok(template, adds), "p", "q", list("wxyz")).startswith(starts)
