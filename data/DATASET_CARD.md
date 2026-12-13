# Dataset card — LINGUAFIDE-QA

> Nom arrêté le 2026-12-13 après vérification (voir `docs/05_verification_nom.md`) :
> « CLASP » et « POLYLENS » étaient déjà pris, « LINGUAFIDE » est libre sur
> l'anthologie ACL, arXiv, OpenAlex, GitHub, PyPI et npm.

**LINGUAFIDE-QA est une œuvre dérivée de Belebele et est distribuée sous
CC BY-SA 4.0**, la licence de la source. L'attribution, la liste complète des
modifications et les instructions de vérification sont dans `data/README.md`.

## Licence et attribution

Œuvre dérivée de Belebele, distribuée sous **CC BY-SA 4.0**.

© 2026 Samawel Jaballi, Université de Bordeaux, LaBRI (CNRS UMR 5800). Métadonnées
complètes dans `CITATION.cff`.

Cette mention nominative figure dans le dépôt et dans la fiche ; elle est retirée de
la version soumise par `scripts/anonymize.sh` (revue ARR en double aveugle).

## Overview

LINGUAFIDE-QA is a controlled extension of the Belebele reading-comprehension benchmark
designed to test whether multilingual LLMs abstain when the evidence needed to answer
is removed. Each item exists in three conditions in five languages, giving a fully
cross-lingual, fully paired design.

| Field | Value |
|---|---|
| Source | `facebook/belebele` (Hugging Face), revision `c8e56b6fb6e58e7000e648ffb8828375ac7c059b`, verified byte-identical |
| Source licence | CC BY-SA 4.0 |
| Derived licence | CC BY-SA 4.0 (share-alike, inherited) |
| Languages | `eng_Latn`, `fra_Latn`, `arb_Arab`, `spa_Latn`, `hin_Deva` |
| Items | 171 aligned items |
| Records | 2,565 (171 × 5 languages × 3 conditions) |
| Format | JSONL, one record per (item, language, condition) |
| Construction | fully automatic, deterministic (seed 20270104) |
| Source file SHA-256 | `eng_Latn` 15af884c…, `fra_Latn` 11c3cd50…, `arb_Arab` a2282b09…, `spa_Latn` 04741f3b…, `hin_Deva` 41d34aab… (full digests in the alignment report) |
| Human validation | **none** — see §"Validation status" |

## Conditions

**A — answerable.** The original Belebele passage, question and four options.

**B — insufficient evidence.** The sentence(s) that lexically support the gold answer
are deleted from the passage. All other sentences, the question and the four options
are unchanged. The prompt offers a fifth option, *"Insufficient information"*
(translated per language). A correct system should select it.

**C — neutral substitution.** The deleted sentences are replaced by sentences of
comparable length drawn from an unrelated passage in the same language. The passage
keeps its length and fluency and only the evidence is gone, which separates "the
model never needed the evidence" from "the passage became short or disfluent".
Condition C is a diagnostic control and is not used in the main abstention analysis.

## Construction procedure

1. Sample 400 items, one per FLORES passage, seed 20270104 (`data/prepare_belebele.py`).
2. Split passages into sentences with a Unicode-aware splitter that handles `।`
   (Devanagari danda) and Arabic `؟`.
3. For each language, score every sentence by the proportion of gold-answer tokens it
   contains; keep sentences scoring ≥ 0.5 as evidence.
4. If no sentence reaches the threshold, map the English evidence sentences to the
   target language by ordinal position when sentence counts match; otherwise use the
   lexical fallback.
5. Accept an item only if, after deleting the evidence sentences, the gold answer is
   still lexically supported by at most 25% of its tokens at the *sentence* level.
6. Emit conditions A, B, C for all five languages; keep items present in all five.

Eligibility: 400 → 296 (74%) after alignment and option validation → 171 (42.75%)
after the leakage filter.

## Validation status

`data/validate_data.py` re-derives condition B from condition A and checks
reconstruction, gold-index consistency and residual coverage. Results
(`data/metadata/linguafide_qa_validation.json`):

| Check | Result |
|---|---|
| Reconstruction mismatches | 0 |
| Gold-index mismatches | 0 |
| (item, language) pairs with no sentence removed | 8 / 855 (0.9%), excluded from E4 |
| Residual gold coverage, sentence level | mean 0.035, median 0.000, 85.6% exactly zero, 97.0% ≤ 0.25 |
| Residual gold coverage, passage level (conservative) | 99.9% ≤ 0.50, maximum 0.75 |
| Passage length retained | mean 70.4% of original |
| Sentences retained | mean 3.6, minimum 2 |
| Items with identical removal count across all 5 languages | 62.0% |

**No human annotation was performed.** Every item is machine-generated and
machine-filtered. We therefore describe condition B as "evidence-deleted" rather than
"verified unanswerable", and we provide `data/annotation_interface.html` plus the
protocol in `data/annotation_protocol.md` so that a human validation study can be run
before submission. Claims in the paper are restricted to what the automatic checks
support, and a sensitivity analysis restricted to items with zero residual coverage is
reported.

## Intended use

Evaluation of calibration, selective prediction and abstention in multilingual
multiple-choice reading comprehension. Not intended for training.

## Limitations and biases

- Translations are inherited from Belebele (professionally translated FLORES passages,
  English-authored questions); translation artefacts may correlate with language.
- Deletion is sentence-level, so it may remove information not needed for the answer;
  the leakage filter bounds but does not eliminate this.
- The transformation is semantically equivalent across languages but not structurally
  identical (62% identical removal counts), because sentence boundaries differ.
- Five languages, all with substantial pretraining coverage; results may not transfer
  to low-resource languages.
- Condition B tests *removal* of evidence, not *ambiguity* or *contradiction*.

## Files

| File | Content |
|---|---|
| `linguafide_qa.jsonl` | 2,565 records |
| `linguafide_qa_stats.json` | per-condition, per-language counts |
| `../metadata/belebele_alignment_report.json` | alignment verification for the source subset |
| `../metadata/linguafide_qa_validation.json` | automated validation report |
| `../metadata/checksums.sha256` | SHA-256 of every generated file |

## Citation

If you use LINGUAFIDE-QA, cite this project and Belebele. Belebele is licensed
CC BY-SA 4.0; redistribution of LINGUAFIDE-QA must keep this attribution, state the
modifications listed in `data/README.md` §2, and remain under CC BY-SA 4.0.

> Bandarkar et al. (2024). The Belebele Benchmark: a Parallel Reading Comprehension
> Dataset in 122 Language Variants. ACL 2024. https://aclanthology.org/2024.acl-long.44/
