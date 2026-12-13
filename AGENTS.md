# AGENTS.md — mémoire de travail du dépôt

## Nature du dépôt

Espace de travail de conception d'un environnement de recherche NLP assisté par
agents, pour un chercheur en NLP (Université de Bordeaux / LaBRI), sur MacBook Air
M3, 16 Go de mémoire unifiée, budget zéro.

Ce dépôt ne contient pas encore d'environnement installé : il contient l'analyse
d'une session précédente (`archive_events/`, `prior_work/`) et la documentation de
conception (`docs/`).

## Règles de travail non négociables

1. Ne jamais présenter une expérience comme exécutée si elle ne l'a pas été.
2. Ne jamais écrire un nombre dans un `.tex` à la main : uniquement via
   `paper/generated/` produit par `scripts/make_tables.py`.
3. Ne jamais écrire une entrée bibliographique de mémoire : extraction depuis
   `lit/anthology.bib` ou Crossref, avec URL/DOI.
4. Toute décision scientifique (question, hypothèse, métrique, seuil) est soumise
   à l'utilisateur avant exécution.
5. Toute installation, tout téléchargement > 5 Go, tout run > 1 h : accord préalable.
6. Un résultat non commité et non poussé n'existe pas (le sandbox précédent a été
   détruit avec 488 lignes de résultats).

## Contexte technique à ne pas réapprendre

- Les logits non quantifiés sont indispensables pour un travail sur la calibration :
  bf16/fp16, donc ≤ 4 B de paramètres sur 16 Go.
- Cache KV Qwen3-4B/8B : ~144 Kio par token → 4,6 Go à 32 k de contexte.
- L'agent et les expériences ne tournent jamais en même temps (16 Go partagés).
- Ollama exige `OLLAMA_CONTEXT_LENGTH >= 22000`, sinon OpenHands se comporte comme
  un chatbot.
- Le CLI OpenHands n'est plus maintenu ; utiliser Agent Canvas.
- `correct_answer_num` de Belebele est en base 1.
- pdflatex ne façonne pas l'arabe ni le devanagari : lualatex + fontspec.

## Fichiers de référence

- `docs/00_compte_rendu.md` — analyse de l'archive, état réel du projet.
- `docs/02_architecture.md` — architecture cible et arborescence.
- `docs/03_plan_installation.md` — phases, commandes, portes de contrôle.
- `prior_work/polylens_snapshot/NOTICE.md` — ce qui est récupérable et ce qui est perdu.
