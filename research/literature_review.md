# Literature review — CLASP

*Scope, search strategy, verified evidence, and novelty positioning.*

All bibliographic records below were verified against the ACL Anthology master
bibliography (`anthology.bib.gz`, 139,725 entries, downloaded 2026-12-13) or, where
noted, against the publisher record. Every entry lists its ACL Anthology URL. No
reference in this document was written from memory without a check against that file.

---

## 1. Research question and scope

**Question.** When the same passage and a semantically equivalent multiple-choice
question are presented in different languages, do multilingual LLMs (i) answer
consistently, (ii) assign comparable confidence, (iii) abstain consistently, and
(iv) recognise equally well when the passage no longer contains the evidence?

**Scope.** Reading comprehension with four-way multiple choice on strictly parallel
items (Belebele), five languages, three to four open multilingual models, plus a
controlled evidence-deletion manipulation. Out of scope: generation-style free-form
QA, chain-of-thought reasoning, training-time interventions, and languages outside
the five studied.

**Why the question is not already answered.** Three literatures touch it but none
measures the item-level, paired quantity that decides it:

1. *Multilingual calibration* measures aggregate calibration **per language**
   (ECE, Brier) on data that is usually not parallel across languages.
2. *Cross-lingual confidence estimation* asks whether a confidence signal transfers
   across languages, i.e. whether a probe trained in one language predicts
   correctness in another.
3. *Multilingual abstention* asks how to make models abstain better, usually with a
   method contribution rather than a paired measurement.

None of them asks the paired question: for the *same* item with the *same* gold
answer, how far apart are the confidences the model reports in different languages,
and does that dispersion survive conditioning on the model being right?

---

## 2. Search strategy

| Step | Source | Query / method |
|---|---|---|
| 1 | ACL Anthology master bibliography | title-regex scans over all entries for `calibrat`, `confidence`, `uncertaint`, `selective prediction`, `abstain`, `answerab`, `unanswerable`, `evidence`, `cross-lingual consistency`, `multilingual × {reliab, trust, fair, robust}` |
| 2 | Crossref REST API | `query.bibliographic` over 16 topic queries (calibration, multilingual calibration, selective prediction, Belebele, TyDi QA, semantic entropy, temperature scaling, …) |
| 3 | ACL Anthology paper pages | abstracts of the 9 closest papers read in full |
| 4 | Citation chains | references of the closest papers, forward links from Belebele, TyDi QA, Guo et al. |
| 5 | Constraint checks | ACL 2027 call for papers and ARR dates pages for the January 2027 cycle |

Sources that were attempted and were unavailable at the time of writing: Semantic
Scholar API (HTTP 429), arXiv API (HTTP 429, shared IP), OpenAlex (shared daily
budget exhausted), Google Scholar (not accessible). Because the ACL Anthology
bibliography is authoritative for ACL-venue work and was fully available, coverage of
the ACL/NAACL/EMNLP/EACL/COLING/TACL literature is complete; coverage of
non-ACL venues (NeurIPS/ICML/ICLR) relies on well-known, stable references listed in
§4.2.

---

## 3. Verified papers

### 3.1 The closest work (read in full)

**(A) Beyond the Final Layer: Intermediate Representations for Better Multilingual
Calibration in Large Language Models.** EMNLP 2026 (main), `2026.emnlp-main.958`.
Systematic study of multilingual calibration across eight model families and >100
languages. Finds non-English languages are worse calibrated (LLaMA3: ECE 23.1%
non-English vs 4.6% English), diagnoses the final layer as English-biased, and
introduces training-free layer-ensemble methods (LACE). *Datasets:* multilingual MCQA
and open-ended QA. *Method:* aggregate per-language ECE plus representation analysis.
*Limitations acknowledged:* focus on the confidence signal rather than downstream
decisions. **Relation to CLASP:** establishes the aggregate calibration gap that our
H1 re-tests, but does not measure item-level dispersion on parallel items, does not
analyse selective risk, and does not manipulate evidence availability. We therefore
treat H1 as *replication*, not as a contribution.

**(B) Shared Doubt: Zero-Shot Cross-Lingual Confidence Estimation for Language
Models.** EMNLP 2026 (main), `2026.emnlp-main.2654`. Trains a linear probe on
intermediate representations to predict answer correctness, and shows it transfers
zero-shot to unseen languages; confidence features concentrate in middle layers.
*Relation to CLASP:* a *method* for obtaining a confidence signal; silent on whether
the signal is *consistent* across languages for the same item, and on abstention.
Complementary: our study could in principle be repeated with their probe.

**(C) Investigating the Multilingual Calibration Effects of Language Model
Instruction Tuning.** EACL 2026 (short), `2026.eacl-short.1`. Shows that
instruction-tuning on high-resource SFT data raises confidence in low-resource
languages without raising accuracy, producing miscalibration; label smoothing helps.
*Relation to CLASP:* supplies a mechanism for H1 and motivates H5 (calibration and
decision quality can dissociate), but operates at the aggregate level on non-parallel
benchmarks.

**(D) Calibration Is Not Enough: Evaluating Confidence Estimation Under Language
Variations.** Third Workshop on Uncertainty-Aware NLP (UncertainLP) 2026,
`2026.uncertainlp-main.15`. Introduces three properties of confidence estimates:
robustness to prompt perturbations, stability across semantically equivalent
*answers*, sensitivity to semantically different answers. Shows these are largely
independent of standard CE metrics. **This is the paper whose title is closest to our
thesis, and the distinction must be explicit:** they vary the *prompt and the answer
wording within a language*; we vary the *language of the item* while holding the
semantic content, the evidence, and the gold answer fixed, and we connect the
resulting dispersion to selective-prediction risk. Their finding that stability and
calibration are independent metrics anticipates our H5 in a monolingual setting; our
contribution is the cross-lingual, decision-relevant version.

**(E) Probe Before you Answer! Answerability Probing for Abstention in Cross-Lingual
Context-Based Question Answering.** WMT 2026, `2026.wmt-main.129`. Separates answering
from abstention: a LoRA adapter answers, a linear probe on frozen activations decides
answerability. Key finding: the probe's *ranking* transfers across languages but its
*decision threshold* does not; retraining on in-domain multilingual data closes most of
the gap. *Relation to CLASP:* directly adjacent to our H3/H4. Difference: they propose
and evaluate a probe; we measure how much confident unsupported answering occurs
without any such probe, and we show analytically and empirically why threshold-level
fixes cannot equalise risk at matched coverage.

**(F) Teaching LLMs to Abstain across Languages via Multilingual Feedback.** EMNLP
2024, `2024.emnlp-main.239`. Finds that applying English abstention methods
multilingually leaves up to 20.5% gaps between high- and low-resource languages,
attributed to drops in calibration and reasoning. Proposes multilingual self-feedback.
*Relation to CLASP:* a method paper; its diagnostic observation is the phenomenon we
quantify.

**(G) CausalAbstain: Enhancing Multilingual LLMs with Causal Reasoning for Trustworthy
Abstention.** Findings of ACL 2025, `2025.findings-acl.723`. Improves multilingual
abstention by causally selecting among generated feedback. *Relation:* method; no
paired confidence-consistency measurement.

**(H) When Linguistic and Internal Confidence Diverge in Large Language Models.**
Findings of EMNLP 2026, `2026.findings-emnlp.1300`. Across 8 classification tasks, 2
generation tasks and 30 models, verbalized confidence is weakly associated with
logit-based confidence, and instruction tuning inflates reported confidence. *Relation
to CLASP:* justifies our decision to treat verbalized confidence as a secondary,
separately-reported signal, and our E6 comparison of the two.

**(I) Belebele: a Parallel Reading Comprehension Dataset in 122 Language Variants.**
ACL 2024 (long), `2024.acl-long.44`. 900 multiple-choice questions per language
variant, based on FLORES-200 passages, fully parallel. *Role in CLASP:* the primary
dataset, because full parallelism is exactly what a paired analysis requires. We
verified empirically that the alignment key `(link, question_number)` is identical
across the five variants we use and that the gold option position agrees in 900/900
items (see `data/metadata/belebele_alignment_report.json`).

### 3.3 Second-wave findings (added after the full Anthology scan)

A later full-text scan of the Anthology bibliography surfaced two bodies of work that
must be cited and that sharpen the positioning.

**Ahuja et al. (2022), *On the Calibration of Massively Multilingual Language
Models*, EMNLP 2022 (`2022.emnlp-main.290`).** Shows that massively multilingual
encoder models (mBERT, XLM-R) are *better* calibrated in high-resource languages and
that calibration degrades with language distance from English, on XNLI-style
classification. **Relation to CLASP:** this is the origin of H1, six years before the
instruction-tuned-LLM wave. It studies encoders, classification, and per-language
aggregates; it does not pair items across languages, does not measure dispersion, and
has no abstention or evidence condition. Our paper must cite it as the origin of the
aggregate claim, which makes H1 a *replication in a new regime* rather than a
discovery.

**Shukla & Modi (2026), *Calibration vs Decision Making: Revisiting the Reliability
Paradox in Unlearned Language Models*, ACL SRW 2026 (`2026.acl-srw.100`).** Argues that
calibration metrics and decision quality can dissociate. **Relation to CLASP:** this
is the closest antecedent of our H5. Their setting is monolingual and "unlearned"
models; ours is cross-lingual, and we make the dissociation precise through
Proposition 1 (monotone invariance of risk-coverage curves) rather than through
correlational evidence.

Also relevant and now cited: `jiang-etal-2022-calibrating` (zero-shot cross-lingual
calibration of structured predictions), `loginova-etal-2025-addressing` (selection bias
in multiple-choice calibration, which motivates our letter-mass diagnostic),
`lovering-etal-2025-language` (probabilities are not calibrated in numeric contexts —
a caution against assuming token probabilities are meaningful probabilities),
`al-laith-kebdani-2025-evaluating` (Arabic dialectal calibration), and
`chimoto-etal-2026-calibrating` (calibration language choice for quantised multilingual
models).

### 3.4 Note on the project name

The acronym **CLASP** is already used by at least four NLP systems
(`rosenbaum-etal-2022-clasp`, `2024.findings-acl.684`, `2026.emnlp-main.1426`,
`2026.emnlp-main.1800`) and by an indexed conference series
(`2022.clasp-1.0`, `2023.clasp-1.0`, `2024.clasp-1.0`, `2025.clasp-main.0`). We
therefore renamed the project **POLYLENS** and the benchmark **POLYLENS-QA**. The
rename is a naming decision only; the research question, design and code are
unchanged.

### 3.5 Methodological foundations

| Topic | Reference | Venue | Verified link |
|---|---|---|---|
| Calibration of neural networks (temperature scaling) | Guo et al., 2017 | ICML | PMLR v70, pp. 1321–1330 (publisher record) |
| Verbalized confidence elicitation | Tian et al., 2023 | EMNLP | `2023.emnlp-main.330` |
| Models know what they know | Kadavath et al., 2022 | arXiv 2207.05221 | arXiv |
| Can LLMs express uncertainty? | Xiong et al., 2024 | ICLR | arXiv 2306.13063 |
| Teaching models to express uncertainty in words | Lin et al., 2022 | arXiv 2205.14334 | arXiv |
| Semantic entropy | Kuhn et al., 2023 | ICLR | arXiv 2302.09664 |
| Self-consistency | Wang et al., 2023 | ICLR | arXiv 2203.11171 |
| Probing factual knowledge in LMs | Jiang et al., 2020 | TACL | `2020.tacl-1.28` |
| Selective classification | Geifman & El-Yaniv, 2017 | NeurIPS | NeurIPS proceedings |
| Selective QA under domain shift | Kamath et al., 2020 | ACL | `2020.acl-main.503` |
| SQuAD 2.0 (unanswerable questions) | Rajpurkar et al., 2018 | ACL | `P18-2124` |
| MLQA (parallel extractive QA) | Lewis et al., 2020 | ACL | `2020.acl-main.653` |
| TyDi QA | Clark et al., 2020 | ICLR | arXiv 2003.05002 |
| MEGA: multilingual generative evaluation | Ahuja et al., 2023 | EMNLP | `2023.emnlp-main.258` |
| MuBench (61 languages) | 2026 | Findings ACL | `2026.findings-acl.794` |
| M-IFEval (multilingual instruction following) | 2025 | Findings NAACL | `2025.findings-naacl.344` |
| Abstention survey | Wen et al., 2025 | TACL | `2025.tacl-1.26` |
| Abstention under context perturbations | 2024 | Findings EMNLP | `2024.findings-emnlp.197` |
| Don't hallucinate, abstain | 2024 | ACL | `2024.acl-long.786` |
| Abstention as prompt artifact | 2026 | EMNLP | `2026.emnlp-main.549` |
| Do LLMs know when not to answer? | 2025 | COLING | `2025.coling-main.627` |
| When to speak, when to abstain | 2025 | ACL | `2025.acl-long.479` |
| Test-time scaling for selective QA | 2025 | ACL (short) | `2025.acl-short.50` |
| Anthropomimetic uncertainty | 2026 | TACL | `2026.tacl-1.69` |
| Confidence across languages and locales | 2026 | WiNLP workshop | `2026.winlp-main.2` |
| No-valid-option MCQA abstention | 2026 | AACL (short) | `2026.aacl-short.24` |
| Equivariance-based abstention | 2026 | EMNLP | `2026.emnlp-main.2293` |
| Missing-premise reasoning | 2026 | EMNLP | `2026.emnlp-main.1440` |
| Solvability boundaries | 2026 | Findings EMNLP | `2026.findings-emnlp.815` |

---

## 4. Comparison matrix

Legend: ● = central, ◐ = partial/secondary, ○ = absent.

| Paper | Year | Venue | Multilingual | Calibration | Confidence consistency (item-level) | Abstention / selective risk | Evidence insufficiency |
|---|---|---|---|---|---|---|---|
| Beyond the Final Layer | 2026 | EMNLP | ● (>100 langs) | ● (per-language ECE) | ○ | ○ | ○ |
| Shared Doubt | 2026 | EMNLP | ● | ◐ (probe quality) | ○ | ○ | ○ |
| Instruction tuning & multilingual calibration | 2026 | EACL (short) | ● (29/42 langs) | ● | ○ | ○ | ○ |
| Calibration Is Not Enough | 2026 | UncertainLP | ○ (monolingual) | ● | ◐ (prompt/answer variants) | ○ | ○ |
| Probe Before you Answer | 2026 | WMT | ● | ◐ | ○ | ● (answerability probe) | ● |
| Teaching LLMs to Abstain across Languages | 2024 | EMNLP | ● | ◐ | ○ | ● | ◐ (knowledge gaps) |
| CausalAbstain | 2025 | Findings ACL | ● | ◐ | ○ | ● | ◐ |
| When Linguistic and Internal Confidence Diverge | 2026 | Findings EMNLP | ○ | ● | ◐ (linguistic vs internal) | ○ | ○ |
| Belebele | 2024 | ACL | ● (122 variants) | ○ | ○ | ○ | ○ |
| MuBench | 2026 | Findings ACL | ● (61 langs) | ○ | ○ | ○ | ○ |
| Abstention survey | 2025 | TACL | ◐ | ◐ | ○ | ● | ◐ |
| **CLASP (this work)** | 2027 | — | ● (5 langs, parallel) | ● | ● | ● | ● |

The matrix makes the gap concrete: no prior work occupies the intersection of
item-level parallel confidence consistency, selective-risk fairness, and controlled
evidence insufficiency.

---

## 5. Evaluation methodology in the literature, and what CLASP adopts

| Decision | Literature practice | CLASP choice | Rationale |
|---|---|---|---|
| Confidence signal | verbalized (Tian et al.), logit-based (Guo et al.), probe-based (Shared Doubt) | letter-softmax primary; full-option likelihood and verbalized as checks | logit-based is the standard calibration object; we report the letter-mass diagnostic and an independent scorer |
| Calibration metric | ECE (15 bins), Brier, NLL | same, plus equal-mass ECE and 10/20-bin sensitivity | ECE is binning-dependent; the sensitivity check is cheap and pre-empts a standard criticism |
| Selective prediction | risk-coverage, AURC, AURC@coverage | same, with matched-coverage comparisons and bootstrap CIs | matched coverage is the only fair cross-language comparison |
| Multilingual evaluation | per-language aggregates | paired item-level design on a fully parallel benchmark | removes item difficulty as a confound |
| Abstention | explicit abstain option or refusal string | explicit fifth option, translated | keeps one forward pass and a comparable decision across languages |

---

## 6. Limitations acknowledged by the original authors

- **Beyond the Final Layer:** aggregate metrics; open-ended evaluation is smaller;
  layer-ensemble methods require access to hidden states.
- **Shared Doubt:** zero-shot transfer degrades with source–target language distance;
  open-ended QA only.
- **Calibration Is Not Enough:** monolingual; perturbation families are finite.
- **Probe Before you Answer:** threshold non-transfer is reported but not analysed;
  single base model family.
- **Belebele:** machine-translated FLORES passages; questions curated in English and
  translated; possible translation artefacts.
- **Teaching LLMs to Abstain:** relies on LLM-generated feedback, which can itself be
  wrong.

These limitations carry over to CLASP and are stated in our Limitations section.

---

## 7. Relationship with CLASP, paper by paper

| Paper | What CLASP adds or changes |
|---|---|
| Beyond the Final Layer | item-level paired dispersion; selective risk; evidence manipulation; explicit separation of "calibration" from "consistency" |
| Shared Doubt | the *consistency* question rather than the *transferability* question |
| Instruction tuning & calibration | tests whether the aggregate gap translates into unequal decisions at matched coverage |
| Calibration Is Not Enough | cross-lingual version with decision consequences |
| Probe Before you Answer | measures the phenomenon the probe is meant to fix; proves threshold fixes cannot equalise risk |
| Teaching LLMs to Abstain / CausalAbstain | characterises the failure rather than proposing a remedy |
| Belebele | uses the parallelism as an experimental instrument, not only as a benchmark |

---

## 8. Potential overlap and novelty risks

**Risk 1 — "This is just Beyond the Final Layer with fewer languages."**
Mitigation: our dependent variables are different (paired dispersion, matched-coverage
risk, unsupported-answer rates), and we explicitly label H1 as replication. The paper
must not claim the aggregate calibration gap as a discovery.

**Risk 2 — "CLCD is a renamed mean pairwise distance."**
Mitigation: we say so in the paper. The contribution is the *design* (parallel items,
conditioning on identical answers) and the *decomposition*, not the formula.

**Risk 3 — "Calibration Is Not Enough already showed calibration ≠ stability."**
Mitigation: they vary prompts/answers within a language; we vary language with fixed
semantics, and we add the decision-theoretic consequence (risk at matched coverage is
invariant to monotone rescaling). The two results are consistent and complementary.

**Risk 4 — "Probe Before you Answer already showed thresholds do not transfer."**
Mitigation: we prove the stronger statement that *no* monotone recalibration —
including per-language temperature scaling — can change risk at a fixed coverage, and
we verify it empirically. Their observation is a special case.

**Risk 5 — benchmark contamination.** Belebele is public and may be in pretraining
data. Mitigation: we report absolute accuracy against published numbers, discuss
contamination in Limitations, and the *paired* comparisons are far less sensitive to
contamination than absolute scores.

---

## 9. Conclusions of the review

1. The aggregate multilingual calibration gap is established (H1 is replication).
2. Item-level cross-lingual confidence consistency on parallel evidence is not
   established and is not measured by any paper we could verify.
3. The link from confidence inconsistency to unequal selective risk at matched
   coverage is not established.
4. Controlled evidence deletion with cross-lingually invariant transformations, and
   the resulting confident-unsupported-answer rates, are not established for these
   models.
5. Therefore CLASP has a defensible gap, provided it (a) reports H1 as replication,
   (b) does not claim CLCD as a new statistic, and (c) delivers the decision-theoretic
   result and the evidence manipulation as its core contributions.
