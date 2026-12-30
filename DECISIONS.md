# Journal des décisions

Toute décision structurante, avec sa date et sa conséquence. Ce fichier n'est jamais
réécrit : une décision qui change est remplacée par une nouvelle entrée qui cite
l'ancienne.

## 2026-12-13 — Décisions du porteur de projet

| Id | Décision | Conséquence appliquée |
|---|---|---|
| D1 | Continuer POLYLENS (projet, conception, données) | périmètre conservé : 5 langues, 3 conditions, Belebele |
| D1b | Le nom « POLYLENS » est rejeté après vérification | renommage complet effectué |
| D1c | **Nom arrêté : LINGUAFIDE / LINGUAFIDE-QA** (validé par le porteur de projet) | macros, chemins, fiche dataset, licence |
| D2 | Cycle ARR de janvier 2027 abandonné, cible = cycle suivant | dates officielles non publiées ; veille via `scripts/check_arr_dates.py` ; « mi-mars 2027 » est une **inférence**, signalée comme telle partout |
| D3 | Les API gratuites servent uniquement de *robustness check*, étiqueté (version + date) | jamais de résultat principal hors modèles locaux |
| D4 | Demande d'accès GPU en cours (PlaFRIM via LaBRI, Jean Zay en accès dynamique GENCI) | protocole à deux paliers, aucun plafond de taille figé |
| D5 | Annotation : plan C si un second annotateur, sinon plan B | échantillon de 200 paires généré, protocole réécrit, interface prête |
| D6 | 3 modèles, 5 langues ; la saturation de confiance est un résultat explicite | saturation en mesure primaire du pré-enregistrement |
| D7 | Autonomie encadrée | étapes soumises à validation ; `PREREGISTRATION.md` gelé avant les runs |

## 2026-12-13 — Nom : LINGUAFIDE arrêté

**Décision du porteur de projet, 2026-12-13 : LINGUAFIDE (système) et
LINGUAFIDE-QA (benchmark).**

Comptes de vérification, refaits après suppression des accolades de protection de
l'anthologie (piège qui rend invisible `{T}y{D}i {QA}` à une recherche de « tydi ») :

| Candidat | Anthologie ACL | arXiv | OpenAlex | GitHub | PyPI | npm | Verdict |
|---|---|---|---|---|---|---|---|
| CLASP | **109** | — | collision | — | — | — | rejeté |
| POLYLENS | 0 | 0 | système de 2005, 277 citations | **31** | libre | libre | rejeté |
| **LINGUAFIDE** | **0** | **0** | **0** | libre | libre | libre | **retenu** |

Appliqué le même jour : `\sys` et `\bench` dans `paper/main.tex`, `data/linguafide_qa/`,
`data/construct_linguafide_qa.py`, fiches et documentation. Le nom scientifique
`linguafide` est choisi pour sa lisibilité en anglais savant (*lingua* + *fide*,
« la confiance qu'on peut accorder selon la langue ») et parce qu'il n'évoque aucun
système existant. Limites de la vérification : `docs/05_verification_nom.md`.

## 2026-12-13 — Reconstruction du code

Le code récupéré de l'archive est l'état des fichiers *après* les éditions de
l'agent, mais *avant* les corrections appliquées par shell, qui ne sont pas
journalisées dans les événements. Ces corrections ont été reconstruites à partir des
traces d'exécution, puis vérifiées par reproduction des résultats :

| Fichier | Correction réappliquée | Preuve |
|---|---|---|
| `data/prepare_belebele.py` | `correct_answer_num` est 1-indexé → `gold_index = … - 1` | 900 clés alignées, accord de position dorée 1.0, 0 incohérence option/réponse |
| `data/construct_linguafide_qa.py` | signature `locate_evidence(sents, gold)` | 400 → 296 → 171 items, 2 565 enregistrements, identiques à la session d'origine |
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

## 2026-12-13 — Bibliographie : les 7 dernières entrées

Les 7 clés hors ACL sont résolues, chacune depuis une source vérifiable, sans
saisie de mémoire :

| Clé | Source | Remarque |
|---|---|---|
| `guo2017calibration` | PMLR v70, métadonnées `citation_*` de la page | pages 1321–1330 vérifiées |
| `geifman2017selective` | `proceedings.neurips.cc`, page de l'article | pas de pages dans les métadonnées : omises plutôt qu'inventées |
| `kadavath2022language` | DataCite, DOI `10.48550/arXiv.2207.05221` | 36 auteurs, préprint arXiv v4 |
| `kuhn2023semantic` | OpenReview, champ `_bibtex` des auteurs | ICLR 2023 |
| `lin2022teaching` | OpenReview, champ `_bibtex` des auteurs | **TMLR 2022, pas ICLR** — corrigé |
| `wang2023selfconsistency` | OpenReview, champ `_bibtex` des auteurs | ICLR 2023 |
| `xiong2024can` | OpenReview, champ `_bibtex` des auteurs | ICLR 2024 |

DBLP a été essayé en premier, comme demandé : l'API répond par un contrôle
anti-robot (HTTP 202, page Anubis), inutilisable depuis un script. OpenReview
(v1 pour ICLR 2023, v2 ensuite) a fourni mieux que DBLP : le BibTeX déposé par les
auteurs eux-mêmes.

## 2026-12-13 — Licence des données

Belebele est sous **CC BY-SA 4.0** (vérifié dans `cardData.license` de l'API Hugging
Face, révision `c8e56b6f…`). LINGUAFIDE-QA en est un dérivé et est donc distribué
sous la même licence, avec attribution et liste des modifications :
`data/README.md` §1–2 et `data/DATASET_CARD.md`. Les 5 fichiers bruts ont été
comparés octet pour octet à la révision épinglée : identiques.

## 2026-12-13 — Gel du pré-enregistrement

`PREREGISTRATION.md` est gelé avant tout run du palier A : hypothèses, métriques,
seuils (κ ≥ 0,60 ; fuite ≤ 0,25 ; couverture appariée 0,80), hypothèses de puissance.
Empreinte : `PREREGISTRATION.sha256`. Toute modification ultérieure va dans §12 du
protocole et ici, jamais en réécrivant le texte gelé.

**Amendé le même jour, avant tout run** (§12) : §6.1 passe de l'hypothèse à la
mesure sur la corrélation intra-passage ; §6.2 (pilote) est **suspendu** en attente
de décision. Empreinte courante : `PREREGISTRATION.sha256`. Aucun résultat de modèle
n'existait au moment des amendements.

## 2026-12-13 — Pilote : option A retenue

Le porteur de projet refuse que le pilote soit tiré dans les 171 items. Tiré dans
les 88 passages FLORES inutilisés, avec la même construction et les mêmes filtres :

| Étape | Benchmark | Pilote |
|---|---|---|
| passages | 400 | 88 |
| éligibles | 296 (74,0 %) | 57 (64,8 %) |
| valides | 171 (42,7 %) | **23 (26,1 %)** |

**Décision : option A.** Le pilote de 23 items a trois usages — valider le pipeline
de bout en bout, mesurer secondes par item et mémoire, contrôler que π̂ ∈ [0,10 ;
0,40]. Il ne sert **pas** à redimensionner l'étude : π n'est pas réestimé pour
recalculer n, et l'analyse principale reste sur les 171 items (plus petit écart
détectable 9,5 points à π = 20 %). Si π̂ sort de la plage, le tableau du §6.1 est
étendu, α et la puissance visée ne bougent pas.

L'écart de rendement (26,1 % contre 42,7 %) n'est **pas** investigué : consigné en
§6.4 du protocole comme observation à rapporter.

## 2026-12-13 — Biais de sélection du filtrage (E7)

Le filtrage écarte 229 items sur 400 (104 non éligibles, 125 dont la transformation
échoue). S'il retient les items faciles, tous les chiffres sont conditionnels.

Ajouté au protocole (§6.3) et implémenté : précision en condition A sur les 171
retenus contre les 229 écartés, par langue, bootstrap par passage dans chaque groupe,
différence par bootstrap à deux échantillons indépendants, Holm sur 5 langues.
Contrôle de validité, pas un test d'hypothèse : on rapporte, on ne réajuste pas.

Coût assumé : 1 145 inférences supplémentaires (229 × 5), ou un run `main` sur 400
items au lieu de 171. `--subset retained|excluded|all` permet de ne payer que ce
qu'on utilise. Étiquettes : `data/selection_bias/selection_audit.jsonl`.

## 2026-12-13 — Regroupement par passage : vérifié

Belebele a bien 900 questions pour 488 passages (412 passages portent 2 questions,
76 en portent une). Vérification sur nos données : **400/400** items de l'échantillon
et **171/171** items du benchmark ont un passage distinct, parce que
`data/prepare_belebele.py` tire un item par `link`.

Conséquence : les items sont indépendants ici, l'approximation de puissance n'est pas
biaisée. Le code a quand même été rendu robuste au cas contraire :
`paired_bootstrap_ci` et `bootstrap_clcd` acceptent des grappes, tous les
rééchantillonnages passent `link`, et `test_one_item_per_passage` échoue si un futur
échantillon introduit plusieurs items par passage.

## 2026-12-13 — Identité, licence, anonymisation

- Identité déclarée **une seule fois**, dans `CITATION.cff` : nom, prénom,
  « Université de Bordeaux, LaBRI (CNRS UMR 5800) ».
- La mention de copyright figure dans `data/README.md` et `data/DATASET_CARD.md`,
  parce que CC BY-SA l'exige dans le fichier distribué.
- `scripts/anonymize.sh` produit `submission/anonymous/` : copie le manuscrit et les
  fiches, remplace nom, affiliation, courriels et chemins personnels, réduit le
  fichier d'anthologie aux 43 entrées citées (6 Mo → 36 Ko), puis **relit la copie et
  échoue** s'il reste un identifiant. Il refuse aussi de tourner tant que
  `CITATION.cff` porte le placeholder, et si les fiches ne portent pas le même nom.
- Vérifié en conditions réelles avec une identité factice, puis remis en attente du
  nom réel : je ne connais pas le nom de l'auteur et ne l'invente pas.

## Déviations par rapport au pré-enregistrement

Aucune : le pré-enregistrement n'est pas encore gelé.

## 2026-12-29 — Runs du palier A conservés, ordre des étapes déclaré

**Décision du porteur de projet : fusionner `runs/tier-a` dans la branche de travail et
consigner la déviation.** Cette entrée remplace la mention « Aucune » de la section
précédente, qui n'est pas réécrite.

1. **Les runs principaux ont précédé le pilote.** La tâche `main` (0,5B et 1,5B,
   171 items × 5 langues, fp32) a tourné le 2026-12-13 (`9a5cae4` à `bcec0b8`). Le pilote
   de scoring sur 23 items (§6.2) devait venir avant ; il n'est toujours pas exécuté à
   cette date. Les runs sont conservés et l'article déclarera cet ordre.
2. **Datation du §12.4.** Le protocole le dit « écrit avant la première exécution de
   E4 ». Il a été commité le 2026-12-14 à 12:43:01 UTC (`c66f04b`), après la fin de
   l'inférence `evidence` (`a7cbcfd`, 12:38:20 UTC) et avec les tables de E4. Son
   antériorité n'est donc pas revendiquée.

Aucune hypothèse, aucun seuil et aucune donnée ne changent. Aucun run n'a été lancé.
Consigné aussi au §12 du protocole, dont l'empreinte est refaite.

## 2026-12-29 — Règle de H2 et troisième modèle

**Décisions du porteur de projet :**

1. **H2 change de test.** L'ancienne règle demandait si une moyenne d'écarts absolus
   dépasse zéro, ce qui est presque toujours vrai. La nouvelle compare les 10 paires de
   langues avec un écart signé et la correction de Holm, sur les questions réussies
   partout. Le changement est postérieur à certains runs ; l'article doit le dire.
2. **EuroLLM-1.7B-Instruct devient le troisième modèle**, pour respecter D6 et
   l'exigence d'un modèle non-Qwen (§4), sous réserve des contrôles préalables.

Texte exact et précisions d'exécution : §12 du protocole, entrées du 2026-12-29.

## 2026-12-30 — EuroLLM : jetons de réponse lus après le prompt

**Correction de code, sans changement du protocole.** Le premier pilote d'EuroLLM s'est
arrêté au garde-fou « masse des options effondrée », sans écrire de ligne. Le code encodait
chaque lettre isolément. Le tokenizer d'EuroLLM donne alors 581, 605, 597, 607, 619, alors
que le modèle répond avec 119758, 119776, 119771, 119774, 119775 (diagnostic sur un item du
pilote : 99,9 % de la probabilité sur ces cinq jetons).

`src/inference/letters.py` lit désormais le jeton qui suit réellement le prompt et refuse
tout cas ambigu. Le seuil du garde-fou (0,5) ne change pas. Pour Qwen, les identifiants
restent 32 à 36, vérifiés sur les 2 440 prompts du benchmark source et du pilote avec le
vocabulaire public de Qwen : les runs existants ne sont pas touchés.

La parité obtenue pour EuroLLM avec les anciens jetons (4,38e-06) ne compte pas et doit être
refaite. Le test de parité contrôle maintenant aussi la masse des options.

## 2026-12-30 — Résultat du pilote (§6.2)

23 items hors benchmark, 5 langues, fp32, MLX, commit des fichiers `6b39c90`. Vérifié sur les
fichiers bruts : 115 lignes uniques par modèle, aucune du benchmark, probabilités, prédictions
et justesse recalculées sans écart.

| Modèle | parité max | mémoire (Go) | s/item | masse min | π̂ [IC95] | justes sur 115 |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 1,15e-05 | 3,32 | 0,186 | 0,992 | 0,287 [0,174 ; 0,400] | 47 (41 %) |
| Qwen2.5-1.5B | 8,12e-07 | 7,33 | 0,551 | 0,998 | 0,357 [0,252 ; 0,452] | 75 (65 %) |
| EuroLLM-1.7B | 5,48e-06 | 7,20 | 0,622 | 0,798 | 0,287 [0,200 ; 0,374] | 22 (19 %) |

**Qwen : pilote valide.** π̂ est dans la plage, le tableau du §6.1 n'a pas à être étendu.

**EuroLLM : contrôles techniques passés, mais effet plancher.** Le hasard est à 25 %. Le modèle
répond B ou D dans 96 cas sur 115, jamais A, et ses logits de lettres varient peu d'un item à
l'autre (écart-type 0,15 à 0,20, contre 0,8 à 3,7 pour Qwen). Son π̂ reflète la répartition des
bonnes réponses, pas une différence entre langues. Quatre lignes en hindi ont une masse sous 0,9.
Deux articles donnent aussi une précision proche du hasard sur Belebele : 0,216 pour la version
Instruct (arXiv 2512.13298, table 3) et 23 à 29 % selon la langue (arXiv 2512.21580, version base
ou Instruct non précisée).

Le protocole ne fixait aucun seuil de précision pour admettre un modèle. Le sort d'EuroLLM est
donc une décision du porteur de projet, **en attente**, prise après lecture du pilote et avant
tout run de ce modèle sur les 171 items : l'article devra le dire et rapporter ce pilote.

`src/inference/run.py` refuse désormais tout prompt de plus de 2 048 jetons, les deux moteurs ne
le tronquant pas du même côté, et accepte une durée maximale (§9).

## 2026-12-30 — Llama 3.2 1B essayé à la place d'EuroLLM

**Décision du porteur de projet**, qui clôt la question laissée en attente ci-dessus. Les
conditions d'admission sont écrites au §12 avant tout run du modèle. Il n'est admis que si son
pilote les remplit toutes. Choisi parce qu'il n'est pas de la famille Qwen, tient en fp32 sous
12 Go et prend officiellement en charge l'anglais, le français, l'espagnol et l'hindi.

Code : date fixe dans le gabarit, jeton de début jamais doublé (`src/inference/prompts.py`,
`render`), précision du pilote et son intervalle affichés par E0. Les prompts de Qwen ne
changent pas.
