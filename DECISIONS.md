# Journal des décisions

Toute décision structurante, avec sa date et sa conséquence. Ce fichier n'est jamais
réécrit : une décision qui change est remplacée par une nouvelle entrée qui cite
l'ancienne.

## 2026-12-13 — Décisions du porteur de projet

| Id | Décision | Conséquence appliquée |
|---|---|---|
| D1 | Continuer POLYLENS (projet, conception, données) | périmètre conservé : 5 langues, 3 conditions, Belebele |
| D1b | Le nom « POLYLENS » est rejeté après vérification | macros du manuscrit en `TBD`, fiche dataset neutralisée, renommage en attente |
| D2 | Cycle ARR de janvier 2027 abandonné, cible = cycle suivant | dates officielles non publiées ; veille via `scripts/check_arr_dates.py` |
| D3 | Les API gratuites servent uniquement de *robustness check*, étiqueté (version + date) | jamais de résultat principal hors modèles locaux |
| D4 | Demande d'accès GPU en cours (PlaFRIM via LaBRI, Jean Zay en accès dynamique GENCI) | protocole à deux paliers, aucun plafond de taille figé |
| D5 | Annotation : plan C si un second annotateur, sinon plan B | échantillon de 200 paires généré, protocole réécrit, interface prête |
| D6 | 3 modèles, 5 langues ; la saturation de confiance est un résultat explicite | saturation en mesure primaire du pré-enregistrement |
| D7 | Autonomie encadrée | étapes soumises à validation ; `PREREGISTRATION.md` gelé avant les runs |

## 2026-12-13 — Nom

- `POLYLENS` : 0 occurrence dans l'anthologie ACL et sur arXiv, mais 31 dépôts
  GitHub et surtout un système de 2005 cité 277 fois. Rejeté.
- Recommandation : `LINGUAFIDE` / `LINGUAFIDE-QA`, libre sur les cinq index
  interrogeables, PyPI et npm. **En attente de validation.** Détail et limites de la
  vérification : `docs/05_verification_nom.md`.

## 2026-12-13 — Reconstruction du code

Le code récupéré de l'archive est l'état des fichiers *après* les éditions de
l'agent, mais *avant* les corrections appliquées par shell, qui ne sont pas
journalisées dans les événements. Ces corrections ont été reconstruites à partir des
traces d'exécution, puis vérifiées par reproduction des résultats :

| Fichier | Correction réappliquée | Preuve |
|---|---|---|
| `data/prepare_belebele.py` | `correct_answer_num` est 1-indexé → `gold_index = … - 1` | 900 clés alignées, accord de position dorée 1.0, 0 incohérence option/réponse |
| `data/construct_clasp_qa.py` | signature `locate_evidence(sents, gold)` | 400 → 296 → 171 items, 2 565 enregistrements, identiques à la session d'origine |
| `data/validate_data.py` | rapport `invalid_pairs` + `frac_le_0.5` | 8 paires invalides, 99,88 % sous 0,5 |
| `src/metrics/loader.py` | `margin()`, dtypes explicites, sous-ensemble de langues par variable d'environnement | tests |
| `experiments/E3` | score = marge top1−top2, bootstrap apparié sur les items | revue |
| `experiments/E1`, `E6` | garde sur les tableaux vides | revue |
| `experiments/E5` | variante identité passée par le même chemin que les autres | revue |
| `experiments/E4` | exclusion des paires invalides, colonne `recovered_gold_rate_B` | revue |

Les chiffres du manuscrit relatifs à la construction des données ont donc été
**revérifiés par exécution**, pas recopiés.

## 2026-12-13 — Deux incohérences trouvées en relisant

1. **Condition C.** Le manuscrit décrivait C comme « evidence only » (on garde la
   preuve, on supprime le reste). Le code implémente une **substitution neutre** (on
   remplace les phrases de preuve par des phrases de même longueur venues d'un autre
   passage). Le code est la trace de ce qui a été exécuté : le manuscrit, la fiche
   dataset et le protocole ont été corrigés sur la version du code. La substitution
   est aussi le meilleur contrôle, puisqu'elle sépare « le modèle n'avait pas besoin
   de la preuve » de « le passage est devenu court ou incohérent ».
2. **Annotation rémunérée.** Le protocole prévoyait « deux annotateurs par langue,
   rémunérés », soit dix annotateurs payants — incompatible avec un budget nul. Réécrit
   selon D5 : un ou deux annotateurs volontaires, coût en temps seulement.

## 2026-12-13 — Bibliographie

`paper/references.bib` et `paper/_anthology_entries.bib` n'ont pas été récupérés : le
manuscrit citait 50 clés sans aucune entrée.

- 43 entrées ont été **régénérées par extraction** depuis `anthology.bib`
  (139 725 entrées) via `scripts/build_bib.py`. Aucune n'est saisie à la main.
- 7 clés restent non résolues, toutes hors ACL (ICML, NeurIPS, ICLR, arXiv) :
  `geifman2017selective`, `guo2017calibration`, `kadavath2022language`,
  `kuhn2023semantic`, `lin2022teaching`, `wang2023selfconsistency`, `xiong2024can`.
  L'API arXiv a renvoyé 429 (« Rate exceeded ») pendant toute la session ; aucune
  entrée n'a donc été écrite de mémoire. Elles sortiront en `[?]` dans le PDF tant
  qu'elles ne seront pas saisies depuis la notice de l'éditeur.
- Deux `\ref` pointaient vers des labels inexistants (`sec:setup`, `app:ablation`) :
  labels ajoutés.

## Déviations par rapport au pré-enregistrement

Aucune : le pré-enregistrement n'est pas encore gelé.
