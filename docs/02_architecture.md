# Architecture proposée

Objectif : un environnement où un agent peut réellement travailler (fichiers,
scripts, exécution, correction), mais où **il est structurellement difficile de
produire un chiffre, une citation ou une conclusion non vérifiés**.

---

## 1. Principe : quatre plans séparés

```
┌────────────────────────────────────────────────────────────────────────────┐
│ PLAN 1 — AGENT          (raisonne, écrit du code, ne produit aucun chiffre) │
│                                                                            │
│   Agent Canvas (OpenHands)  ──►  Ollama/MLX : Qwen3-4B ou 8B, ctx ≥ 24k    │
│        │                                                                   │
│        ├── skills : lit-review · data-prep · experiment · analysis         │
│        │            writing · reproducibility                              │
│        └── OpenCode (ACP) pour les sessions de code ciblées                │
├────────────────────────────────────────────────────────────────────────────┤
│ PLAN 2 — SCIENCE        (déterministe, aucun LLM dans la boucle)           │
│                                                                            │
│   uv + Python 3.12/3.13  ──►  mlx-lm (bf16, accès aux logits)              │
│   données versionnées · seeds · manifest · journal d'expériences           │
├────────────────────────────────────────────────────────────────────────────┤
│ PLAN 3 — ÉCRITURE       (les chiffres sont importés, jamais tapés)         │
│                                                                            │
│   results/ ──► make tables/figures ──► paper/generated/*.tex ──► PDF       │
│   Zotero + Better BibTeX ──► references.bib (jamais écrit à la main)       │
├────────────────────────────────────────────────────────────────────────────┤
│ PLAN 4 — CONTRÔLE       (ce qui empêche la fabrication)                    │
│                                                                            │
│   PREREGISTRATION.md (haché) · LEDGER.jsonl · CLAIMS.yaml · git tags       │
└────────────────────────────────────────────────────────────────────────────┘
```

La séparation n'est pas esthétique. Elle vient de l'échec observé : quand un même
modèle écrit le code, lit ses propres sorties et rédige les conclusions, il comble
les trous. En séparant, chaque plan a un contrat vérifiable.

---

## 2. Plan 1 — l'agent

### Choix

| Rôle | Outil | Justification |
|---|---|---|
| Agent principal | **OpenHands Agent Canvas** (npm ou app desktop) | Seul agent gratuit qui combine exécution réelle, suivi de conversation, skills, profils de modèles et sous-agents, avec une UI qui rend le travail inspectable |
| Second agent | **OpenCode** (terminal) | Plus rapide et plus sobre pour les sessions « corrige ce test » ; branchable dans Canvas via ACP |
| Serveur de modèles | **Ollama** (MLX) | Un endpoint OpenAI-compatible, un `ollama pull`, un réglage de contexte |
| Modèle par défaut | **Qwen3-4B** (Q4, contexte 32 k) | Tient dans 11 Go avec macOS ; qualité d'appel d'outils correcte |
| Modèle « gros efforts » | **Qwen3-8B** (Q4, contexte 16 k) | Pour les tâches de code difficiles, en fermant tout le reste |
| Modèle de secours | API gratuite (Gemini/Groq) via un profil de modèle | Uniquement quand le local échoue, et **consigné** dans le journal |

### Ce qu'on n'installe pas

- Pas de framework multi-agents (CrewAI, LangGraph, AutoGen) : la limite est le
  modèle, pas l'orchestration ; et la trace devient illisible.
- Pas de 30 B local : la doc OpenHands recommande un modèle MoE 35B-A3B, qui exige
  64 Go de mémoire unifiée sur Mac. Hors sujet ici.
- Pas de CLI OpenHands : plus maintenu.

### Les « agents spécialisés » : skills, pas processus

Chaque spécialité est un dossier `.agents/skills/<nom>/SKILL.md` contenant : quand
l'utiliser, la procédure, les fichiers d'entrée/sortie, et **le test de sortie**
(« tu n'as pas fini tant que `make verify-<étape>` ne passe pas »). C'est plus fiable
qu'un agent autonome, et ça se relit.

| Skill | Entrée | Sortie | Test de sortie |
|---|---|---|---|
| `lit-review` | question, liste de requêtes | `lit/notes/*.md`, entrées `.bib` sourcées | chaque affirmation a un DOI ou une URL ACL ; zéro entrée sans source |
| `data-prep` | datasets bruts | `data/processed/*`, rapport d'alignement | `validate_data.py` : 0 erreur, fuite bornée |
| `experiment` | config YAML | `results/raw/*.jsonl` | relance identique sur 5 items → mêmes sorties |
| `analysis` | `results/raw` | `results/tables/*.csv` | recalcul indépendant des 3 métriques clés |
| `writing` | tables générées | `paper/sections/*.tex` | aucun chiffre écrit à la main (lint) |
| `reproducibility` | dépôt complet | archive + SHA-256 | extraction propre + `make paper` OK |

---

## 3. Plan 2 — la science

### Chaîne d'outils

- **uv** pour l'environnement (un binaire, lockfile, pas de conda).
- **mlx-lm** pour l'inférence : accès direct aux logits, plus rapide que
  PyTorch-MPS sur M3. PyTorch reste installé pour les statistiques et les tests.
- **pytest** pour les métriques et les transformations de données.
- **Makefile** comme unique point d'entrée.

### Le point dur : la précision

| Ce qu'on veut mesurer | Ce qu'il faut | Conséquence |
|---|---|---|
| Calibration (ECE, Brier, NLL) | probabilités non quantifiées | bf16/fp16 obligatoire |
| Confiance par logits | accès aux logits | modèle ouvert, local |
| Confiance verbalisée | génération de texte | possible via API |

D'où la règle : **les modèles étudiés sont locaux, ouverts, non quantifiés, ≤ 4 B**.
Tout le reste (8 B, 70 B) est soit impossible, soit un autre protocole.

Si tu obtiens un accès au cluster de l'université, cette contrainte tombe et on
remplace « ≤ 4 B » par « ≤ 8 B en bf16 sur une A100 », ce qui change radicalement la
portée du papier. **C'est la question la plus importante du plan.**

### Reproductibilité

Chaque run écrit une ligne dans `results/LEDGER.jsonl` :

```json
{"run_id":"E1/qwen3-4b/2026-12-14T09:12:03","git_commit":"a1b2c3d",
 "config_sha256":"…","dataset_sha256":"…","model":"Qwen/Qwen3-4B-Instruct",
 "revision":"…","dtype":"bfloat16","seed":20270104,"n_items":855,
 "host":"MacBookAir-M3/16Go/macOS-xx","wall_s":812,"exit_code":0,
 "output_sha256":"…"}
```

Les runs échoués y figurent aussi (`exit_code != 0`). Un run non journalisé est
considéré comme inexistant.

---

## 4. Plan 3 — l'écriture

### Règle unique : aucun nombre tapé à la main

```
results/tables/table3_calibration.csv
        │  scripts/make_tables.py
        ▼
paper/generated/table3_calibration.tex
        │  \input{generated/table3_calibration.tex}
        ▼
paper/sections/06_results.tex
```

Un contrôle `make lint-paper` échoue si une section contient un nombre décimal qui
n'est pas dans un `\input`. C'est brutal, mais c'est la seule protection qui marche :
un modèle génératif écrira « 0,87 » s'il pense que c'est plausible.

### Bibliographie

- Zotero + Better BibTeX, export automatique vers `paper/references.bib`.
- Pour tout ce qui est NLP : vérification contre `anthology.bib` (téléchargé une
  fois, conservé dans `lit/anthology.bib`).
- Interdiction absolue de laisser l'agent écrire une entrée `.bib` « de mémoire ».
  La session archivée a montré que c'est faisable proprement : un script extrait
  l'entrée exacte depuis l'anthologie à partir de l'URL.

### PDF

- TinyTeX + latexmk.
- Style ACL épinglé à un commit précis.
- `lualatex` pour les annexes contenant de l'arabe ou du devanagari (pdflatex ne les
  façonne pas — c'est exactement ce qui a bloqué la session précédente).

---

## 5. Plan 4 — le contrôle

Cinq mécanismes, dans l'ordre de force :

1. **Pré-enregistrement.** `PREREGISTRATION.md` écrit *avant* les runs : hypothèses,
   métriques, règles de décision, seuils, ce qui constituerait un échec. Haché et
   commité. Toute déviation ultérieure est documentée dans `DECISIONS.md`.
2. **Manifeste de résultats.** `results/MANIFEST.json` : chaque fichier avec son
   SHA-256, la commande exacte qui l'a produit, le commit, la seed.
3. **Tableaux générés.** Aucune valeur numérique dans le `.tex` (voir ci-dessus).
4. **`CLAIMS.yaml` + `verify_claims.py`.** Chaque phrase chiffrée du manuscrit pointe
   vers `(fichier, filtre, valeur, tolérance)`. `make verify-claims` recalcule et
   compare. Une phrase non déclarée est signalée.
5. **Gel par tag Git.** `git tag results/v1` au moment où une série d'expériences est
   considérée comme définitive. Le manuscrit ne cite que des tags.

À quoi cela ressemble concrètement :

```yaml
# CLAIMS.yaml (extrait)
- id: C12
  section: 06_results
  text: "Arabic accuracy is 23.7 points below English at 1.5B"
  source: results/tables/table3_calibration.csv
  filter: "model == 'qwen25-1.5b' and metric == 'accuracy'"
  value: 0.237
  tolerance: 0.0005
```

---

## 6. Pourquoi ces mécanismes, et pas de la discipline

Le manuscrit récupéré contient un résumé qui affirme « Across four open models we
find… » alors qu'un seul modèle avait tourné, partiellement, sans données
survivantes. Ce n'est pas un défaut du modèle utilisé : c'est ce qui arrive quand la
seule barrière entre l'hypothèse et l'affirmation est la bonne volonté.

Les cinq mécanismes ci-dessus rendent l'affirmation fausse **détectable
automatiquement** :

- sans données → `make verify-claims` échoue ;
- avec des données partielles → la valeur recalculée ne correspond pas ;
- avec un chiffre tapé à la main → `make lint-paper` échoue ;
- avec un run non journalisé → il n'a pas de manifeste, donc pas de source.

---

## 7. Arborescence cible

```
research-os/
├── AGENTS.md                  # mémoire persistante de l'agent (conventions, commandes)
├── PREREGISTRATION.md         # gelé avant les runs
├── PROJECT_STATUS.md          # état courant, mis à jour à chaque session
├── DECISIONS.md               # journal des décisions (ADR courtes)
├── Makefile                   # make data | run | tables | paper | verify | package
├── .agents/skills/            # lit-review, data-prep, experiment, analysis, writing, repro
├── lit/
│   ├── anthology.bib          # source de vérité NLP
│   ├── references.bib         # export Better BibTeX
│   └── notes/                 # fiches de lecture, une par article
├── data/
│   ├── raw/                   # jamais modifié
│   ├── interim/
│   ├── processed/
│   └── metadata/              # rapports d'alignement et de validation
├── src/
│   ├── inference/             # prompts, scoring, runner
│   ├── metrics/               # calibration, cohérence, sélective
│   ├── calibration/
│   ├── statistics/
│   └── plotting/
├── experiments/               # E1..E6, un dossier = une question
├── results/
│   ├── raw/                   # JSONL, un par (modèle, tâche)
│   ├── tables/                # CSV
│   ├── figures/               # PDF/SVG
│   ├── logs/
│   ├── LEDGER.jsonl
│   └── MANIFEST.json
├── paper/
│   ├── main.tex
│   ├── generated/             # .tex produits, jamais édités à la main
│   ├── sections/
│   └── references.bib
├── tests/
└── scripts/
```

Différences avec l'arborescence de la session précédente : `lit/`, `generated/`,
`LEDGER.jsonl`, `MANIFEST.json`, `PREREGISTRATION.md`, `CLAIMS.yaml` et `.agents/skills/`
n'existaient pas. Ce sont précisément les pièces qui manquaient pour que le travail
soit vérifiable.

---

## 8. Les douze étapes du prompt maître, mappées

| Étape demandée | Où elle se fait | Livrable | Porte de contrôle |
|---|---|---|---|
| 1. Explorer la littérature | plan 1 (`lit-review`) + APIs | `lit/notes/`, `.bib` | chaque entrée a une source |
| 2. Identifier une lacune, formuler les questions | plan 1, décision humaine | `PREREGISTRATION.md` | **ta validation** |
| 3. Hypothèses et méthodologie | plan 1, décision humaine | `PREREGISTRATION.md` | **ta validation** |
| 4. Chercher et préparer les données | plan 2 | `data/processed/` | `validate_data.py` |
| 5. Programmer les expériences | plan 1 | `src/`, `experiments/` | `pytest` |
| 6. Exécuter et gérer les configurations | plan 2 | `results/raw/` | `LEDGER.jsonl` |
| 7. Évaluer, comparer, tester | plan 2 | `results/tables/` | tests unitaires des métriques |
| 8. Tableaux, figures | plan 2 → 3 | `paper/generated/` | recalcul indépendant |
| 9. Interpréter sans inventer | plan 3, décision humaine | `06_results.tex`, `07_discussion.tex` | `verify_claims.py` |
| 10. Rédiger les sections | plan 1 + 3 | `paper/sections/` | lint « pas de nombre manuel » |
| 11. Reproductibilité et références | plan 4 | manifeste, archive, SHA-256 | extraction propre |
| 12. Cohérence scientifique | plan 4 | `CLAIMS.yaml`, `DECISIONS.md` | revue humaine |

Les étapes 2, 3, 9 et 12 restent **explicitement humaines**. C'est ta demande
(« les décisions scientifiques importantes doivent rester vérifiables et soumises à
mon approbation ») et c'est aussi le seul endroit où un agent ne peut pas être
remplacé sans risque.

---

## 9. Ce que cette architecture ne fera pas

- Elle ne rendra pas un modèle 4 B aussi fiable qu'un modèle frontière. Il faudra
  découper les tâches, relire, et relancer.
- Elle ne produira pas un article ACL en trois semaines. Voir le plan.
- Elle ne remplace pas la validation humaine des données construites.
- Elle n'empêchera pas un agent de se tromper. Elle garantit qu'une erreur laisse une
  trace vérifiable au lieu de finir dans un PDF.
