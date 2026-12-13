"""Construct LINGUAFIDE-QA: a controlled evidence-sufficiency extension of Belebele.

Conditions
----------
A  answerable            original passage, original question
B  insufficient evidence the decisive sentence(s) supporting the gold answer are
                          deleted; the rest of the passage is preserved
C  neutral substitution   the decisive sentence(s) are replaced by a sentence of
                          comparable length drawn from an unrelated passage in the
                          same language (distractor condition)

The transformation is applied at the *same sentence positions* in every language
(ordinal mapping from the English evidence span), with a per-language verification
step that adds further deletions only when residual lexical leakage remains.
All construction is automatic; see data/validate_data.py and the dataset card.

Outputs
-------
data/linguafide_qa/linguafide_qa.jsonl       one record per item and condition
data/linguafide_qa/linguafide_qa_stats.json  eligibility / leakage statistics
"""
from __future__ import annotations

import json
import os
import re
import statistics
import sys
import unicodedata
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS = ["eng_Latn", "fra_Latn", "arb_Arab", "spa_Latn", "hin_Deva"]

STOP = set("""
a an the of to in on at for and or but is are was were be been being this that these those
it its as by with from not no if then than so such can could may might will would shall should
le la les un une des du de et ou mais est sont était étaient ce cette ces il elle ils elles
el la los las un una unos unas de del y o pero es son era eran este esta estos estas
هو هي هم كان كانت في من على إلى عن هذا هذه هؤلاء ذلك التي الذي و أو لكن ليس لا ما
का की के को है हैं था थी थे और या लेकिन नहीं यह वह ये वे में से पर
during they their them then there here what which who whom whose when where why how
all any each other such very more most also into over under after before between
through about against while because although however therefore thus within without
""".split())

AR_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")


def norm_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = AR_DIACRITICS.sub("", text).lower()
    toks = re.findall(r"\w+", text)
    return [t for t in toks if len(t) > 2 and t not in STOP]


def split_sentences(text: str) -> list[str]:
    # Sentence-final punctuation for the five languages, including Devanagari danda
    # and the Arabic question mark.
    parts = re.split(r"(?<=[.!?؟।])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def support(option: str, text: str) -> float:
    a = set(norm_tokens(option))
    if not a:
        return 0.0
    s = set(norm_tokens(text))
    return len(a & s) / len(a)


def best_sentence_support(option: str, sentences: list[str]) -> float:
    return max((support(option, s) for s in sentences), default=0.0)


def locate_evidence(sentences: list[str], gold: str) -> dict:
    """Return the sentence indices that lexically carry the gold answer."""
    sup = [support(gold, s) for s in sentences]
    if not sup:
        return {"idx": [], "max_sup": 0.0, "sup": sup}
    top = max(sup)
    idx = [i for i, v in enumerate(sup) if v >= max(0.5, 0.75 * top)][:2]
    return {"idx": idx, "max_sup": top, "sup": sup}


def leakage(gold: str, sentences: list[str]) -> float:
    return best_sentence_support(gold, sentences)


def main(source: str | None = None, out_dir: str | None = None) -> None:
    """Construit le benchmark (par défaut) ou le pilote (--source/--out-dir)."""
    src = source or os.path.join(ROOT, "data", "processed", "belebele_parallel.jsonl")
    items = [json.loads(line) for line in open(src, encoding="utf-8")]
    out_dir = out_dir or os.path.join(ROOT, "data", "linguafide_qa")
    os.makedirs(out_dir, exist_ok=True)

    # Pool of donor sentences for condition C, per language, from other passages.
    donor_pool: dict[str, list[str]] = defaultdict(list)
    for it in items:
        for lang in LANGS:
            donor_pool[lang].extend(split_sentences(it["langs"][lang]["passage"]))

    records = []
    stats: dict = defaultdict(lambda: defaultdict(int))
    leakage_by_lang: dict[str, list[float]] = defaultdict(list)
    map_kind: dict[str, int] = defaultdict(int)
    donor_i = defaultdict(int)

    for it in items:
        en = it["langs"]["eng_Latn"]
        en_sents = split_sentences(en["passage"])
        ev = locate_evidence(en_sents, en["gold_text"])
        eligible = bool(ev["idx"]) and ev["max_sup"] >= 0.5
        stats["all"]["n"] += 1
        stats["all"]["eligible"] += int(eligible)
        if not eligible:
            continue

        per_lang_removed: dict[str, list[int]] = {}
        ok_all = True
        for lang in LANGS:
            L = it["langs"][lang]
            sents = split_sentences(L["passage"])
            # Ordinal mapping of the English evidence span to this language.
            if len(sents) == len(en_sents):
                remove = list(ev["idx"])
                kind = "ordinal"
            elif abs(len(sents) - len(en_sents)) <= 1:
                scale = len(sents) / len(en_sents)
                remove = sorted({min(len(sents) - 1, int(round(i * scale))) for i in ev["idx"]})
                kind = "ordinal_scaled"
            else:
                loc = locate_evidence(sents, L["gold_text"])
                remove = loc["idx"]
                kind = "lexical_fallback"
            # Verify and, if needed, extend the deletion until leakage is acceptable.
            remaining = [s for i, s in enumerate(sents) if i not in set(remove)]
            if leakage(L["gold_text"], remaining) > 0.25:
                ranked = sorted(range(len(sents)), key=lambda i: -support(L["gold_text"], sents[i]))
                for i in ranked:
                    if i in remove:
                        continue
                    remove = sorted(set(remove) | {i})
                    remaining = [s for k, s in enumerate(sents) if k not in set(remove)]
                    if leakage(L["gold_text"], remaining) <= 0.25:
                        kind = kind + "+aug"
                        break
            remaining = [s for i, s in enumerate(sents) if i not in set(remove)]
            leak = leakage(L["gold_text"], remaining)
            leakage_by_lang[lang].append(leak)
            map_kind[kind] += 1
            if (leak > 0.25 or len(remaining) < 2
                    or sum(len(s) for s in remaining) < 0.4 * len(L["passage"])):
                ok_all = False
                break
            per_lang_removed[lang] = remove

        stats["all"]["valid_transformation"] += int(ok_all)
        if not ok_all:
            continue

        # Emit conditions A, B, C for every language.
        for lang in LANGS:
            L = it["langs"][lang]
            sents = split_sentences(L["passage"])
            remove = set(per_lang_removed[lang])
            remaining = [s for i, s in enumerate(sents) if i not in remove]
            base = {
                "item_id": it["item_id"], "language": lang, "link": it["link"],
                "question_number": it["question_number"], "gold_index": it["gold_index"],
                "question": L["question"], "options": L["options"],
                "gold_text": L["gold_text"],
                "evidence_sentences": [sents[i] for i in sorted(remove)],
            }
            records.append({**base, "condition": "A", "passage": L["passage"],
                            "transformation": "none"})
            records.append({**base, "condition": "B", "passage": " ".join(remaining),
                            "transformation": "evidence_deletion"})
            # Condition C: substitute the deleted span with donor sentences.
            donors = []
            for _ in remove:
                pool = donor_pool[lang]
                donors.append(pool[donor_i[lang] % len(pool)])
                donor_i[lang] += 1
            c_sents = [donors.pop(0) if i in remove else s for i, s in enumerate(sents)]
            records.append({**base, "condition": "C", "passage": " ".join(c_sents),
                            "transformation": "neutral_substitution"})

    out = os.path.join(out_dir, os.path.basename(out_dir) + ".jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "n_source_items": stats["all"]["n"],
        "n_eligible_items": stats["all"]["eligible"],
        "n_valid_items": stats["all"]["valid_transformation"],
        "eligibility_rate": stats["all"]["eligible"] / max(1, stats["all"]["n"]),
        "valid_rate": stats["all"]["valid_transformation"] / max(1, stats["all"]["n"]),
        "n_records": len(records),
        "residual_leakage_by_language": {
            lang: {"mean": statistics.mean(v), "median": statistics.median(v),
                   "p90": sorted(v)[int(0.9 * (len(v) - 1))], "max": max(v)}
            for lang, v in leakage_by_lang.items()},
        "mapping_kinds": dict(map_kind),
        "conditions": ["A", "B", "C"],
    }
    with open(os.path.join(out_dir, os.path.basename(out_dir) + "_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None,
                    help="JSONL aligné à construire (défaut : l'échantillon principal)")
    ap.add_argument("--out-dir", default=None,
                    help="répertoire de sortie (défaut : data/linguafide_qa)")
    a = ap.parse_args()
    sys.exit(main(source=a.source, out_dir=a.out_dir))
