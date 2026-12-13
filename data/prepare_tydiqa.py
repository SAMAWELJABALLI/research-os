"""Prepare a four-way multiple-choice version of the TyDi QA gold-passage task.

TyDi QA \citep{clark2020tydi} contains natively collected questions, not translations,
and covers only two of our five languages (English and Arabic). It is therefore used as
an *external replication* of the language gap, not as a paired benchmark: no
cross-lingual dispersion can be computed on it.

Construction: for each item, the gold minimal answer is the correct option and three
distractor options are sampled from the minimal answers of other items *in the same
language*, excluding any string that occurs in the passage. Option order is shuffled
with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANG_MAP = {"english": "eng_Latn", "arabic": "arb_Arab"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-language", type=int, default=150)
    ap.add_argument("--seed", type=int, default=20270104)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/tydiqa", "secondary_task", split="validation")
    rng = random.Random(args.seed)
    out = []
    for hf_lang, flores in LANG_MAP.items():
        rows = [r for r in ds if r["language"] == hf_lang or r["id"].startswith(hf_lang)]
        if not rows:
            rows = [r for r in ds if r["id"].split("-")[0] == hf_lang[:2]]
        pool = [r["answers"]["text"][0] for r in rows if r["answers"]["text"]]
        pool = sorted({p.strip() for p in pool if 1 <= len(p.strip()) <= 60})
        rng.shuffle(rows)
        kept = 0
        for r in rows:
            if kept >= args.per_language:
                break
            ans = r["answers"]["text"][0].strip() if r["answers"]["text"] else ""
            if not (1 <= len(ans) <= 60):
                continue
            ctx = r["context"]
            distractors = []
            tries = 0
            while len(distractors) < 3 and tries < 200:
                tries += 1
                cand = rng.choice(pool)
                if cand.lower() == ans.lower() or cand in ctx or cand in distractors:
                    continue
                distractors.append(cand)
            if len(distractors) < 3:
                continue
            options = distractors + [ans]
            rng.shuffle(options)
            out.append({
                "item_id": f"tydi-{flores}-{kept:04d}",
                "language": flores,
                "condition": "A",
                "passage": ctx,
                "question": r["question"],
                "options": options,
                "gold_index": options.index(ans),
                "gold_text": ans,
                "source": "tydiqa_secondary",
            })
            kept += 1
        print(f"{hf_lang}: {kept} items")

    os.makedirs(os.path.join(ROOT, "data", "processed"), exist_ok=True)
    path = os.path.join(ROOT, "data", "processed", "tydiqa_mc.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} items to {path}")


if __name__ == "__main__":
    main()
