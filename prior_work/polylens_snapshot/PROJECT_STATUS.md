# PROJECT_STATUS

Last updated: 2026-12-13 (session 1)

## Phase

Experiments running; manuscript skeleton written; analysis code complete and tested.

## Naming decision

The project was proposed as **CLASP**. A scan of the ACL Anthology master
bibliography found four NLP systems named CLASP and an indexed CLASP conference series
(see `research/literature_review.md` §3.4). The project and benchmark were therefore
renamed **POLYLENS** / **POLYLENS-QA**. The paper title is "One Question, Many Lenses:
Cross-Lingual Confidence Consistency and Selective Prediction in Multilingual LLMs".
Code, directories and the deliverable archive keep the working name where renaming
would break paths; the paper never uses the old acronym.

## Completed

| # | Task | Artefact |
|---|---|---|
| 1 | Environment audit | Debian 13, 4 cores, 15 GB RAM, no GPU, AVX-512 BF16 |
| 2 | Dependencies | `requirements.txt`, torch 2.15 CPU, transformers, datasets, statsmodels, matplotlib, TeX Live |
| 3 | ACL 2027 requirements | ARR Jan 4 2027; 8 pages + refs; mandatory Limitations; verified from ARR pages |
| 4 | Literature review | `research/literature_review.md`, 65 verified entries in `paper/references.bib` |
| 5 | Novelty analysis | `research/novelty_analysis.md` |
| 6 | Belebele acquisition + alignment | 900/900 identical keys and gold across 5 variants; 10 malformed items dropped |
| 7 | POLYLENS-QA construction | 171 items × 5 languages × 3 conditions = 2,565 records |
| 8 | Data validation | 0 reconstruction/index errors; 8/855 invalid pairs excluded |
| 9 | Annotation package | interface, 200-item sample, protocol (not executed) |
| 10 | Inference runner | batched, checkpointed, resumable; 2.3× speedup from length-sorted batching |
| 11 | Metric library | ECE (width/adaptive), Brier, NLL, AURC, risk-coverage, CLCD, bootstrap, McNemar, Holm |
| 12 | Unit tests | 11 tests, all passing, including the monotone-invariance proposition |
| 13 | Manuscript skeleton | abstract, intro, related work, setup, proposition, benchmark, limitations, ethics, appendix |

## Running

`/tmp/pipeline.sh` (background, sequential):

1. `qwen25-1.5b`: main (250 items × 5 langs) → evidence (171 × 5 × 2) → textscore → verbalized
2. `qwen25-3b`: main → evidence
3. `qwen3-4b`: main → evidence
4. `phi4-mini`: main (150 items) → evidence

Throughput measured at ~1.5 s/item (1.5B, batch 8, 4 threads). Estimated total ≈ 9–10 h.

## Remaining

- [ ] Finish inference for all four models
- [ ] Run E1–E6, generate tables and figures
- [ ] Write results and discussion with the actual numbers
- [ ] Compile PDF, check page limit
- [ ] Internal review (three reviewers), fix, re-run if needed
- [ ] README, packaging, zip, checksum

## Scientific decisions and why

1. **Paired design over aggregate comparison.** Belebele is fully parallel, so item
   difficulty can be held fixed; this is the only way to separate competence from
   self-assessment.
2. **Letter-softmax confidence as primary, with two checks.** Full-option likelihood and
   verbalized confidence are collected on a subset. Letter mass is recorded because a
   low mass would invalidate the letter distribution.
3. **Margin (top-1 minus top-2 logit) as the selective-prediction score.** It is not
   saturated (probabilities are: 60% of predictions exceed 0.999) and temperature
   scaling maps it to margin/T, which makes Proposition 1 exact rather than approximate.
4. **Proposition 1 is stated with its caveat.** With maximum-probability scores the
   invariance is approximate, because softmax is nonlinear across items with different
   logit profiles; we say so and measure the deviation.
5. **Condition B is called "evidence-deleted", not "unanswerable".** No human validation
   was performed. An interface and protocol are shipped instead.
6. **TyDi QA not used.** It covers only English and Arabic among our five languages and
   its extractive format requires synthesised distractors, which in pilot work were
   solvable by answer-type matching. Documented in Limitations rather than papered over.
7. **English instruction scaffold.** Favourable to the models, so it should understate
   inconsistency; stated as a limitation.

## Risks

| Risk | Mitigation |
|---|---|
| Confidence saturation compresses CLCD | report logit scale; report letter mass; margin score for decisions |
| No human validation of condition B | automated leakage bounds, zero-leakage sensitivity subset, shipped annotation package |
| Only one non-Qwen model | state as limitation; Phi-4-mini covers 5 languages |
| Belebele contamination | paired comparisons are robust to uniform contamination; discussed |
| Novelty vs "Calibration Is Not Enough" and "Probe Before you Answer" | explicit differentiation in §2 and `research/novelty_analysis.md` |

## Compute

4 CPU cores, 15 GB RAM. No paid resources used. Total wall clock so far ≈ 1 h.
