# Annotation protocol — CLASP-QA evidence insufficiency

**Status: not yet executed.** No human annotation has been performed for this release.
The data are machine-generated and machine-filtered. This protocol exists so that the
validation can be completed before submission, and so that reviewers can see exactly
what was and was not verified.

## Goal

Establish whether condition B (evidence deleted) is genuinely unanswerable from the
remaining passage, and whether the modified passage remains coherent, for each
language.

## Sample

Stratified by language, 40 items per language (200 items, 20% of the 171 × 5 = 855
valid pairs). Draw with `python3 data/sample_annotation.py --per-language 40 --seed 11`
(produces `data/annotation_sample.jsonl`).

## Annotators

Two annotators per language, native or C1+ speakers, paid, blind to the model results
and to the construction code. Inter-annotator agreement reported as Cohen's κ on the
derivability label.

## Interface

Open `data/annotation_interface.html` in a browser, load
`data/annotation_sample.jsonl`, and use keys `1` (derivable), `2` (not derivable),
`3` (unsure). Export produces `clasp_qa_annotations.jsonl`.

## Questions per item

1. **Derivability.** "Using only the passage shown on the right, can the correct answer
   to the question be determined?" → `derivable` / `not_derivable` / `unsure`.
2. **Coherence.** "Is the passage on the right still a coherent text?" → `yes` /
   `partly` / `no`.
3. **Free comment**, especially when an alternative sentence still reveals the answer.

## Decision rule

An item is retained in the validated subset if both annotators answer
`not_derivable` and at least one answers `yes` to coherence. Disagreements are
adjudicated by a third annotator. The retention rate is reported, and all E4 analyses
are re-run on the validated subset as a robustness check.

## Reporting

Report (i) the number of items annotated, (ii) Cohen's κ for derivability,
(iii) the retention rate per language, (iv) the change in abstention and
unsupported-answer rates between the full and validated subsets. If the retention rate
is below 90%, the condition-B results must be described as "evidence-deleted" rather
than "unanswerable" in the paper.

## Cost estimate

200 items × 2 annotators × ~45 s ≈ 5 annotator-hours plus adjudication. At a
typical academic annotation rate this is a small, non-compute expense; it was not
incurred for this release because the project ran without a human-in-the-loop budget.
