# research-os — environnement de recherche NLP assisté par agents

**LINGUAFIDE** — cross-lingual confidence consistency and selective prediction.
Benchmark **LINGUAFIDE-QA**, dérivé de Belebele sous CC BY-SA 4.0, 5 langues,
3 conditions. Cible : cycle ARR suivant celui de janvier 2027 (dates non publiées ;
« mi-mars 2027 » est une inférence).

Licences : code sous **MIT** (`LICENSE`), jeu de données sous **CC BY-SA 4.0**
(héritée de Belebele, `data/README.md`).

État : **données reconstruites et vérifiées, aucune installation, aucune expérience.**
Nom arrêté. Voir `PROJECT_STATUS.md`.

## Lire dans cet ordre

1. `PROJECT_STATUS.md` — où en est le projet, ce qui est vrai, ce qui manque.
2. `DECISIONS.md` — les décisions prises et leurs conséquences.
3. `PREREGISTRATION.md` — le protocole, à geler avant les runs.
4. `docs/00_compte_rendu.md` — analyse de l'archive d'origine.
5. `data/README.md` — licence CC BY-SA 4.0, attribution Belebele, modifications.
6. `docs/05_verification_nom.md` — vérification du nom, limites.
7. `docs/01` à `docs/04` — audit des solutions gratuites, architecture, plan
   d'installation, décisions.

## Arborescence

```
paper/            manuscrit LaTeX (ACL), sections vides de résultats
src/              bibliothèques : inférence, métriques, prédiction sélective, stats
experiments/      E0 pilote, E1–E6, E7 biais de sélection
data/             acquisition, construction, validation, interface d'annotation
tests/            12 tests, dont l'invariance de la proposition
scripts/          audit machine, veille ARR, figures, tables, puissance, anonymisation
research/         revue de littérature, analyse de nouveauté, protocole v0
docs/             comptes rendus et plans
prior_work/       note de provenance des fichiers récupérés de l'archive
archive_events/   830 événements JSON de la session d'origine (ignoré par git)
```

## Vérifier l'état des données

```bash
python3 data/prepare_belebele.py 400
python3 data/construct_linguafide_qa.py
python3 data/validate_data.py
python3 data/sample_annotation.py --per-language 40
python3 -m pytest tests -q
```
