# Novelty analysis — CLASP

*Answers to the six required novelty questions, based on the verified review in
`literature_review.md`.*

---

## 1. What has already been done?

1. **Aggregate multilingual calibration gaps.** Calibration quality differs by
   language, with non-English languages worse calibrated; the gap is large and
   survives across model families and task formats (Beyond the Final Layer, EMNLP
   2026; instruction-tuning effects, EACL 2026 short). Mechanisms proposed: English-biased
   final layer; instruction tuning inflating confidence without accuracy.
2. **Cross-lingual confidence transfer.** A probe on intermediate representations
   trained in one language predicts correctness in others, better than it transfers
   thresholds (Shared Doubt, EMNLP 2026; Probe Before you Answer, WMT 2026).
3. **Multilingual abstention methods.** Multilingual feedback and causal selection
   improve abstention (EMNLP 2024; Findings ACL 2025).
4. **Monolingual confidence stability.** Confidence should be stable under
   semantically equivalent prompts/answers and sensitive to different answers;
   stability is largely independent of calibration (UncertainLP 2026).
5. **Verbalized vs internal confidence.** They diverge; instruction tuning inflates
   verbalized confidence (Findings EMNLP 2026).
6. **Parallel multilingual benchmarks.** Belebele (ACL 2024) provides 900 parallel
   items per language variant; MLQA (ACL 2020) provides parallel extractive QA;
   TyDi QA (ICLR 2020) provides language-specific (non-parallel) QA.

## 2. What remains insufficiently investigated?

| Gap | Evidence that it is open |
|---|---|
| Item-level confidence dispersion across languages on *identical* items | no paper in the verified set measures it; the closest (UncertainLP 2026) varies prompts/answers, not languages |
| Dispersion *conditional on the model giving the same answer* | not reported anywhere in the verified set |
| Whether dispersion implies unequal selective risk at matched coverage | selective prediction is studied monolingually or without parallel items |
| Whether monotone recalibration can fix cross-lingual risk inequality | Probe Before you Answer observes threshold non-transfer but does not analyse the class of monotone transforms |
| Controlled, cross-lingually invariant evidence deletion and confident unsupported answering | answerability is studied with probes; the base-rate of confident unsupported answers under a controlled manipulation is not reported for these models |

## 3. What distinguishes CLASP from the closest three papers?

**vs. Beyond the Final Layer (EMNLP 2026).** They estimate per-language ECE on
largely non-parallel data and propose representation-level remedies. CLASP holds the
item fixed and asks whether *the same question* receives the same confidence. Their
unit is the language-model pair; ours is the (item, language) pair, with item as a
random effect. We also add two dependent variables they do not study: selective risk
at matched coverage and unsupported-answer rates under evidence deletion.

**vs. Calibration Is Not Enough (UncertainLP 2026).** They establish that stability
under semantically equivalent variations is a dimension of confidence quality
independent of calibration — in English. CLASP is the cross-lingual analogue, but not
a translation of it: the variation is the language of the entire item (passage,
question, options), which changes tokenisation, morphology and pretraining exposure
simultaneously. We also convert the consistency question into a decision question
(risk at matched coverage), which they do not.

**vs. Probe Before you Answer (WMT 2026).** They build a probe that separates
answering from abstention and report that its threshold does not transfer across
languages. CLASP measures the phenomenon the probe targets — how often models answer
confidently when the evidence has been removed — and proves that the threshold
problem is not fixable by recalibration alone: any monotone transformation preserves
within-language ranking, hence preserves risk at a given coverage. Their finding is a
special case of our Proposition 1.

## 4. Is the contribution sufficiently original for ACL?

**Yes, with precise framing.** The original elements are:

- **O1 (measurement).** First paired, item-level measurement of cross-lingual
  confidence dispersion on strictly parallel evidence, with a decomposition that
  separates competence differences from confidence-only differences.
- **O2 (decision theory).** Proposition 1: global and language-specific temperature
  scaling are strictly monotone within language, so they cannot change the
  risk-coverage curve of any language; they can only change coverage under a shared
  threshold. Empirically verified, and it explains why per-language threshold tuning
  is not a fairness fix.
- **O3 (manipulation).** A controlled, cross-lingually invariant evidence-deletion
  protocol (CLASP-QA) with automated validation of residual leakage, used to measure
  confident unsupported answering and confidence-based answerability detection.
- **O4 (synthesis).** Evidence that calibration quality, confidence consistency and
  selective-risk equality are three distinct properties that do not co-vary.

What is *not* claimed as original: ECE, Brier, NLL, temperature scaling, risk-coverage
curves, AURC, the mean-pairwise-difference form of CLCD, Belebele, or the existence of
a multilingual calibration gap.

## 5. What experiments would reviewers expect?

| Expected experiment | Where CLASP delivers it |
|---|---|
| Per-language accuracy and calibration with CIs | E1, Table 3, Fig. 1–2 |
| Paired significance testing across languages | E1/E3, McNemar + paired bootstrap, Holm correction |
| Binning sensitivity for ECE | E6, 10/15/20 bins + equal-mass |
| At least two confidence-extraction methods | E6: letter softmax, full-option likelihood, verbalized |
| Selective prediction with a random baseline and threshold policies | E3, Table 5 |
| Calibration intervention (global and per-language) | E5, Table 7 |
| Evidence-insufficiency condition with validation | E4, Table 6, CLASP-QA stats |
| Multiple model families | Qwen2.5-1.5B, Qwen2.5-3B, Qwen3-4B, Phi-4-mini |
| Ablations (prompting, extraction, language set) | E6 |
| Reproducibility package | scripts, configs, tests, checksums |
| Honest limitations and ethics | dedicated sections |

Reviewers would *also* expect a larger language set, a non-Qwen model for every
language, and human validation of the constructed unanswerable items. We address the
first two partially (Phi-4-mini; five languages) and the third by shipping an
annotation interface and explicitly labelling the data as machine-generated. These
are stated as limitations, not hidden.

## 6. What would constitute a fatal novelty objection?

1. **"CLCD is a known statistic presented as new."** Fatal only if we claimed it. We
   do not: the paper states it is the mean pairwise absolute difference (Gini mean
   difference), and the contribution is the paired design and decomposition.
2. **"The aggregate calibration gap is already known."** Fatal only if H1 were the
   headline. It is not: the paper reports H1 as replication and headlines O1–O4.
3. **"Risk-coverage invariance under monotone transforms is trivial."** It is simple,
   but its consequence is not: it rules out an entire family of remedies that the
   applied literature keeps proposing, and it is verified empirically. We present it
   as a proposition with a one-line proof, not as a deep theorem, and we do not
   overclaim.
4. **"The unanswerable condition is not really unanswerable."** This is the strongest
   genuine threat. Mitigation: automated leakage validation (residual gold-answer
   coverage ≤ 0.25), reporting of the eligibility rate, a shipped annotation
   interface, and a sensitivity analysis restricted to items with zero residual
   leakage.

---

## Decision

Proceed. The paper must (i) frame H1 as replication, (ii) state plainly that CLCD is
not a new statistic, (iii) lead with the paired measurement, the decision-theoretic
proposition, and the evidence manipulation, and (iv) report every negative or null
result.
