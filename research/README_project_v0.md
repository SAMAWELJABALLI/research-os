> **Document historique (v0, 2026-12-13, avant renommage).** Le projet s'appelle
> désormais **LINGUAFIDE** et le benchmark **LINGUAFIDE-QA**. Les chemins cités ici
> (`clasp_qa/`, `construct_clasp_qa.py`, `POLYLENS-QA`) ont été renommés depuis.
> Voir `README.md` à la racine.

# POLYLENS — One Question, Many Lenses

Code, data and manuscript for *"One Question, Many Lenses: Cross-Lingual Confidence
Consistency and Selective Prediction in Multilingual LLMs"*, a study of whether
multilingual LLMs assign comparable confidence and make comparable abstention decisions
when the same item is presented in different languages.

**Working name.** The project was proposed under the acronym *CLASP*. A scan of the ACL
Anthology found four NLP systems named CLASP and an indexed CLASP conference series, so
the project and benchmark were renamed POLYLENS / POLYLENS-QA. Directories keep the
working name where renaming would break paths; the manuscript never uses the old
acronym.

## What is in the paper

1. A paired measurement of cross-lingual confidence dispersion on strictly parallel
   items, decomposed by joint correctness pattern, so that confidence inconsistency is
   separated from competence differences.
2. A proposition, with proof and empirical verification: because temperature scaling is
   monotone within a language, neither global nor language-specific recalibration can
   change selective risk at a fixed coverage. It can equalise coverage, not risk.
3. POLYLENS-QA, a controlled three-condition extension of Belebele (answerable,
   evidence-deleted, evidence-only) in five languages, with automated leakage bounds and
   an annotation package that was *not* executed.
4. A dissociation between three properties that are usually conflated: calibration
   quality, confidence consistency, and equality of selective risk.

## Repository layout

```
configs/            experiment configurations (pilot, full, models)
data/               download, preparation, benchmark construction, validation
  raw/              downloaded Belebele (not redistributed in the archive)
  processed/        aligned parallel items
  clasp_qa/         POLYLENS-QA records (CC BY-SA 4.0)
  metadata/         alignment report, validation report, checksums
src/
  inference/        batched, resumable inference and prompt templates
  confidence/       confidence extraction (letters, full-option likelihood, verbalized)
  calibration/      temperature scaling, ECE, reliability curves
  selective_prediction/  risk-coverage, AURC, thresholds
  metrics/          loaders, consistency, dispersion
  statistics/       paired bootstrap, McNemar, Holm, cluster-robust regression
experiments/        E1..E6, each a self-contained run.py writing to results/tables
results/
  raw/              per-item JSONL inference outputs
  tables/           CSV/JSON outputs of the analyses
  logs/             inference and analysis logs
scripts/            orchestration, table and figure generation, packaging
paper/              LaTeX source, bibliography, compiled PDF
tests/              unit tests for metrics and data invariants
research/           literature review, novelty analysis, protocol, internal review
```

## Quickstart

```bash
pip install -r requirements.txt          # CPU-only environment, no GPU needed

python3 data/download.py                 # Belebele from the Hugging Face Hub
python3 data/prepare_belebele.py 400     # sample, verify alignment, write parallel file
python3 data/construct_clasp_qa.py       # conditions A/B/C
python3 data/validate_data.py            # automated validation, writes metadata reports

# inference: ~1.5 s/item for a 1.5B model on 4 CPU cores
bash scripts/run_model.sh Qwen/Qwen2.5-1.5B-Instruct qwen25-1.5b \
     main,evidence,textscore,verbalized 250 8

# analyses (each writes results/tables/*)
for e in E1_calibration E2_consistency E3_abstention E4_insufficient_evidence \
         E5_calibration_interventions E6_ablation; do
  python3 experiments/$e/run.py
done

python3 scripts/make_tables.py           # -> paper/tables/*.tex
python3 scripts/make_figures.py          # -> paper/figures/*.pdf
cd paper && latexmk -pdf main.tex        # or: pdflatex + bibtex, twice
```

Tests:

```bash
python3 -m pytest tests -q
```

## Reproducing each table and figure

| Output | Produced by |
|---|---|
| Table 1 (dataset) | `data/validate_data.py`, `data/metadata/clasp_qa_stats.json` |
| Table 2 (models) | Hugging Face model metadata, `configs/models.yaml` |
| Table 3 (accuracy, calibration) | `experiments/E1_calibration/run.py` |
| Table 4 (dispersion) | `experiments/E2_consistency/run.py` |
| Table 5 (selective prediction) | `experiments/E3_abstention/run.py` |
| Table 6 (evidence insufficiency) | `experiments/E4_insufficient_evidence/run.py` |
| Table 7 (interventions) | `experiments/E5_calibration_interventions/run.py` |
| Table 8 (ablations) | `experiments/E6_ablation/run.py` |
| Figures 1–7 | `scripts/make_figures.py` |

## Compute

Everything runs on CPU. The reference environment is Debian 13, 4 cores, 15 GB RAM, no
GPU, Python 3.13. Total inference for the paper is roughly 10k forward passes. Because
of this budget, the larger models run a reduced but fully crossed subset of items (120
items for the main task, 100 for the evidence task) nested inside the 1.5B model's full
171-item run; the runner encodes this in `scripts/run_model.sh` and the paper states it.

## Data and licensing

- Code: MIT (`LICENSE`).
- POLYLENS-QA: CC BY-SA 4.0, inherited from Belebele. Attribution in `LICENSE` and
  `data/CLASP_QA_DATASET_CARD.md`.
- Model weights are **not** redistributed; they are downloaded from the Hugging Face Hub
  under their own licences.

## Honesty notes

- No human validation of the evidence-deleted condition was performed. The data are
  machine-generated and machine-filtered, the paper says so, and an annotation interface
  plus protocol are provided (`data/annotation_interface.html`,
  `data/annotation_protocol.md`).
- TyDi QA was not used: it covers only two of the five languages and its extractive
  format requires synthesised distractors that change the task. See Limitations.
- Every number in the paper is produced by the scripts above. No table is hand-edited.
