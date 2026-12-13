"""Build the aligned, parallel Belebele subset used by LINGUAFIDE.

Alignment key: (link, question_number). Belebele is human-translated, so the same
key denotes the same passage and question in every language variant.

Outputs
-------
data/processed/belebele_parallel.jsonl
    One record per aligned item:
    {item_id, link, question_number, gold_index, langs: {lang: {passage, question,
     options[4], gold_text}}}
data/metadata/belebele_alignment_report.json
    Verification evidence (key-set identity, gold-position identity, duplicates).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]


def load_lang(lang: str) -> list[dict]:
    path = os.path.join(ROOT, "data", "raw", "belebele", f"{lang}.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(n_items: int = 300, seed: int = 20270104, mode: str = "sample") -> None:
    """mode="sample" tire l'échantillon principal, mode="pilot" les passages restants.

    En mode pilote, on prend les passages FLORES qu'aucun item de l'échantillon
    n'utilise, un item par passage, avec les mêmes filtres. Le pilote sert à
    estimer le taux de discordance ; il est disjoint de LINGUAFIDE-QA par
    construction.
    """
    data = {lang: load_lang(lang) for lang in LANGS}
    keys = {lang: [(r["link"], r["question_number"]) for r in data[lang]] for lang in LANGS}

    report: dict = {"languages": LANGS, "per_language_rows": {k: len(v) for k, v in data.items()}}
    report["duplicate_keys"] = {
        lang: len(keys[lang]) - len(set(keys[lang])) for lang in LANGS
    }
    report["key_sets_identical"] = all(set(keys[l]) == set(keys[LANGS[0]]) for l in LANGS)
    if not report["key_sets_identical"]:
        raise SystemExit("Alignment failure: key sets differ across languages")

    index = {lang: {(r["link"], r["question_number"]): r for r in data[lang]} for lang in LANGS}
    all_keys = sorted(set(keys[LANGS[0]]))
    report["n_aligned_keys"] = len(all_keys)

    # Gold option position must agree across languages: it is a property of the
    # parallel item, and disagreement would confound position with language.
    # correct_answer_num is 1-based in Belebele; convert to 0-based below.
    gold_pos = {k: {lang: int(index[lang][k]["correct_answer_num"]) for lang in LANGS}
                for k in all_keys}
    report["gold_position_agreement"] = sum(
        1 for k in all_keys if len(set(gold_pos[k].values())) == 1) / len(all_keys)

    # Options must be non-empty and distinct within an item, in every language.
    # Items failing this in any language are excluded: a degenerate option set in
    # one language would break the paired comparison.
    bad_items, bad_keys = [], set()
    for k in all_keys:
        for lang in LANGS:
            opts = [index[lang][k][f"mc_answer{i}"] for i in range(1, 5)]
            if any(not o.strip() for o in opts) or len({o.strip().lower() for o in opts}) < 4:
                bad_items.append({"key": list(k), "lang": lang})
                bad_keys.add(k)
    report["invalid_option_records"] = len(bad_items)
    report["excluded_items"] = len(bad_keys)
    all_keys = [k for k in all_keys if k not in bad_keys]

    # Sample items, stratified over FLORES passages so that no passage dominates.
    rng = random.Random(seed)
    by_link: dict[str, list] = {}
    for k in all_keys:
        by_link.setdefault(k[0], []).append(k)
    links = sorted(by_link)
    rng.shuffle(links)
    if mode == "pilot":
        used = set()
        main_path = os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
        if os.path.exists(main_path):
            used = {json.loads(l)["link"] for l in open(main_path, encoding="utf-8")}
        links = [l for l in links if l not in used]
    chosen: list = []
    for link in links:
        if len(chosen) >= n_items:
            break
        chosen.append(rng.choice(sorted(by_link[link])))
    chosen.sort()
    report["n_sampled_items"] = len(chosen)
    report["n_unique_passages"] = len({k[0] for k in chosen})

    out_path = os.path.join(ROOT, "data", "processed",
                            "belebele_pilot.jsonl" if mode == "pilot" else "belebele_parallel.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for i, k in enumerate(chosen):
            item = {
                "item_id": (f"bblp-{i:04d}" if mode == "pilot" else f"bbl-{i:04d}"),
                "link": k[0],
                "question_number": k[1],
                "gold_index": gold_pos[k][LANGS[0]] - 1,
                "langs": {},
            }
            for lang in LANGS:
                r = index[lang][k]
                item["langs"][lang] = {
                    "passage": r["flores_passage"],
                    "question": r["question"],
                    "options": [r[f"mc_answer{j}"] for j in range(1, 5)],
                    "gold_text": r[f"mc_answer{int(r['correct_answer_num'])}"],
                }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report["sampling"] = {"n_items": n_items, "seed": seed, "mode": mode,
                          "strategy": "one item per FLORES passage, random"}
    if mode == "pilot":
        report["n_unused_passages"] = len(links)
    report["sha256"] = {lang: sha256_file(os.path.join(ROOT, "data", "raw", "belebele", f"{lang}.jsonl"))
                        for lang in LANGS}
    report["processed_sha256"] = sha256_file(out_path)
    meta_path = os.path.join(ROOT, "data", "metadata",
                             "belebele_pilot_report.json" if mode == "pilot"
                             else "belebele_alignment_report.json")
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("n_items", nargs="?", type=int, default=300)
    ap.add_argument("--pilot", action="store_true",
                    help="tirer dans les passages FLORES que l'échantillon principal n'utilise pas")
    args = ap.parse_args()
    main(n_items=args.n_items, mode="pilot" if args.pilot else "sample")
