# Experimental protocol

*Pre-registered style description of what is run, on what, and how it is judged. Written
before the results were analysed; the hypotheses are stated in
`paper/sections/03_problem_setup.tex`.*

## 1. Design

Fully crossed design: 171 items × 5 languages × 3 evidence conditions, four models.
Every item is the same semantic content in every language, with the same gold answer.

| Factor | Levels |
|---|---|
| Item | 171 parallel Belebele items |
| Language | English, French, Arabic, Spanish, Hindi |
| Condition | A answerable, B evidence deleted, C neutral substitution (same length) |
| Model | Qwen2.5-1.5B, Qwen2.5-3B, Qwen3-4B, Phi-4-mini |

## 2. Inference

- One forward pass per (item, language, condition); no sampling.
- `bfloat16`, SDPA attention, 4 CPU threads, batch 8, prompts sorted by length.
- Confidence = softmax over the option-letter logits at the final position.
- Secondary signals on a 30-item subset: full-option sequence likelihood, verbalized
  percentage.
- Everything checkpointed to JSONL; runs resume by skipping completed tuples.

## 3. Analysis plan

| Experiment | Question | Primary metric | Inference |
|---|---|---|---|
| E1 | Does calibration differ by language? | ECE, Brier, NLL per language | bootstrap CI over items |
| E2 | Is confidence inconsistent on identical items? | CLCD (probability and centred-logit) | bootstrap CI; subset by correctness pattern |
| E3 | Is selective risk unequal at matched coverage? | risk at 0.5/0.7/0.9 coverage, AURC | paired bootstrap of the risk gap |
| E3b | Does threshold policy change risk? | coverage and risk under shared vs per-language thresholds | dev/test split |
| E4 | Is evidence insufficiency detected equally? | abstention rate, confident-unsupported rate, detection AUROC | bootstrap CI; McNemar A vs B |
| E5 | Does recalibration fix inequality? | ECE, CLCD, AURC, risk@0.7 before/after | dev-fitted T, test evaluation |
| E6 | Do the conclusions depend on the measurement choices? | extraction method, binning, language subset | reported, not tested |

## 4. Decision rules fixed in advance

1. **Significance.** A difference is reported as a finding only if the 95% paired
   bootstrap interval excludes zero and it survives Holm correction across the four
   pairwise language comparisons. Effect sizes are always reported.
2. **Matched coverage, not matched threshold.** Cross-language risk comparisons are made
   at equal coverage. Comparing at a shared threshold is reported separately, because it
   confounds risk with coverage.
3. **No test-set tuning.** Temperatures and thresholds are fitted on the 40% dev split;
   the 60% test split is used once.
4. **Null results are reported.** If H2, H3, H4 or H5 is not supported, the paper says so
   and the abstract is rewritten accordingly.
5. **Saturation.** If probability-scale confidence is saturated, the logit scale is the
   primary scale for dispersion and this is stated.

## 5. Failure handling

| Failure | Response |
|---|---|
| A model does not load or is gated | substitute a model from another family; record the substitution |
| Language out of distribution for a model | report per-language accuracy; if at chance, exclude the language for that model and say so |
| Inference interrupted | rerun the same command; completed rows are skipped |
| Analysis script error | fix and rerun; no results are edited by hand |
| Result contradicts a hypothesis | keep the result; rewrite the claim |

## 6. What would falsify the main claims

- H2 falsified if CLCD among items that are correct in every language is
  indistinguishable from zero at the resolution of the bootstrap interval.
- H3 falsified if the risk gap at matched coverage has an interval containing zero for
  all models.
- The decision-theoretic claim is not empirical: it is a proposition. It would be
  falsified by a counterexample to monotone invariance, which cannot exist; what can
  fail is the empirical check that curves coincide, and that check is reported.
- H4 falsified if abstention on condition B does not differ from abstention on condition
  A, i.e. models do not answer more often when evidence is missing.
