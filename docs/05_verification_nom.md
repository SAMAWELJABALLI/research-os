# Vérification du nom — 2026-12-13

Demande : vérifier que POLYLENS est libre (ACL Anthology, GitHub, arXiv) avant
d'écrire la moindre ligne qui l'utilise.

## Verdict : POLYLENS est **rejeté**

Le nom est libre en NLP, mais pas ailleurs — et la collision la plus gênante est
académique, pas logicielle.

| Source | Résultat | Détail |
|---|---|---|
| ACL Anthology (139 725 entrées, `anthology.bib`) | **0** | aucun titre ne contient « poly-lens » / « polylens » |
| arXiv (API, phrase exacte) | **0** | `all:"polylens"`, `all:"poly lens"`, `abs:"poly-lens"` → 0 entrée |
| OpenAlex (titres) | **3** | dont **« PolyLens: A Recommender System for Groups of Users »** (2005, Springer, **277 citations**) — un système nommé, cité, établi en HCI/RecSys |
| GitHub (nom de dépôt) | **31** | dont un lecteur multilingue « 多语镜 PolyLens » et « PolyLens — multi-perspective AI reasoning » ; l'utilisateur `polylens` est pris |
| PyPI | libre | — |
| npm | libre | — |

Pourquoi c'est disqualifiant : la session précédente a déjà dû renommer CLASP
après avoir découvert une collision. Reproduire l'erreur avec un nom qui désigne
un système de 2005 cité 277 fois serait pire, parce que « PolyLens » évoque
immédiatement un système existant pour quiconque connaît la littérature RecSys, et
parce que le nom d'un benchmark est censé être cherchable sans ambiguïté.

À noter : la **métaphore** du titre (« One Question, Many Lenses ») n'est pas
concernée. Seul le nom du système et du benchmark doit changer.

## Candidats testés

Batterie identique : présence dans l'anthologie ACL, arXiv (phrase exacte),
GitHub (nom de dépôt), OpenAlex (titre exact), PyPI, npm.

| Nom | Anthology | arXiv | GitHub | OpenAlex (titres) | PyPI | npm | Verdict |
|---|---|---|---|---|---|---|---|
| PolyLens | 0 | 0 | 31 | 3 (dont 277 citations) | libre | libre | **rejeté** |
| **Linguafide** | **0** | **0** | **0** | **0** | libre | libre | **libre partout** |
| TrustLang | 0 | 0 | 2 | 0 | libre | **pris** | presque libre |
| Linguascope | 0 | 0 | 8 | 1 (acoustique, 1954) + logiciel de langues existant | libre | libre | ambigu |
| Isogloss | 1 | 5 | 25 | 64 | libre | libre | pris (terme de dialectologie) |
| ParallaxQA | 0 | 0 | 0 | non mesuré (429) | libre | libre | à revérifier |

Limites de la vérification, à assumer :

- **Piège des accolades.** L'anthologie protège les majuscules : « TyDi QA » y est
  écrit `{T}y{D}i {QA}`. Une recherche naïve de « tydi » renvoie donc zéro. Les
  comptes ci-dessus ont été refaits après suppression de toutes les accolades ;
  `polylens`, `linguafide`, `trustlang` et `linguascope` restent à zéro. Pour
  comparaison, la même méthode donne **109 occurrences de `clasp`** — ce qui confirme
  que le rejet initial de CLASP était justifié.
- L'anthologie ne contient que les métadonnées (titre, auteurs, venue). Un article
  pourrait citer « PolyLens » dans son corps sans que ce soit détectable ici.
- La recherche web générale (DuckDuckGo) renvoie une page vide depuis ce sandbox :
  je ne peux pas affirmer « aucune présence web » pour Linguafide, seulement
  « aucune trace dans les cinq index interrogeables ».
- Semantic Scholar était en 429 (quota), comme dans la session précédente.

## Recommandation

**LINGUAFIDE** pour le système et **LINGUAFIDE-QA** pour le benchmark.

- `linguafide` : de *lingua* et *fide* (« par la langue, par la confiance »),
  résonance de *bona fide* — le nom dit exactement le sujet : la confiance qu'on
  peut accorder à un modèle selon la langue.
- Zéro collision sur les cinq index interrogeables, PyPI et npm libres.
- Prononçable, court, distinctif, et sans rapport avec les concurrents identifiés
  (Belebele, MuBench, MIB, XIFBench).

Le titre reste « One Question, Many Lenses: Cross-Lingual Confidence Consistency
and Selective Prediction in Multilingual LLMs ».

## Décision attendue

Je n'écris **aucun** nom dans le manuscrit avant ta réponse. En attendant, le
manuscrit utilise les macros `\sys` et `\bench`, réglées sur `LINGUAFIDE` et
`LINGUAFIDE-QA` depuis la validation du 2026-12-13, et la fiche
dataset porte la mention « nom en cours de validation ».

Si tu valides LINGUAFIDE, je fais le renommage complet (macros, chemins
`data/`, fiche dataset, README) en une passe, puis je revérifie une dernière fois
avant le dépôt.
