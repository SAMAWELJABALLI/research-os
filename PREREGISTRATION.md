# Pré-enregistrement

**Version 0.1 — projet, non gelée.** À geler après ta validation de D4 (accès
calcul) et du nom. Une fois gelé, ce fichier n'est plus modifié : toute déviation
va dans `DECISIONS.md` avec sa justification et sa date.

Nom du système et du benchmark : **non arrêté** (voir `docs/05_verification_nom.md`).

---

## 1. Question de recherche

À contenu sémantique identique présenté dans plusieurs langues, les modèles de
langage multilingues produisent-ils (i) des prédictions cohérentes, (ii) des
niveaux de confiance comparables, (iii) des abstentions fiables lorsque la preuve
disponible est insuffisante ?

## 2. Hypothèses, sous forme falsifiable

| Id | Énoncé | Ce qui la réfuterait |
|---|---|---|
| H1 | La qualité de calibration diffère entre langues, à précision contrôlée | intervalles de confiance des écarts d'ECE chevauchant zéro après correction |
| H2 | Pour un même item, la confiance diffère entre langues même quand la réponse est identique et correcte dans toutes | dispersion conditionnelle non distinguable de zéro |
| H3 | À couverture appariée, le risque sélectif diffère entre langues | écarts de risque à couverture appariée non significatifs après Holm |
| H4 | Les modèles ne reconnaissent pas également l'insuffisance de preuve selon la langue | taux d'abstention sous condition B non distinguables entre langues |
| H5 | La calibration et la cohérence de confiance sont des propriétés distinctes | ordre des langues par ECE identique à l'ordre par dispersion, et recalibration réduisant la dispersion |

H1 est une **réplication** (établie pour les encodeurs par Ahuja et al. 2022 et pour
les LLM instruct par des travaux de 2026). Elle n'est pas présentée comme une
découverte.

## 3. Design

- **Source** : Belebele (ACL 2024, CC BY-SA 4.0, révision HF `c8e56b6f`).
- **Langues** : `eng_Latn`, `fra_Latn`, `arb_Arab`, `spa_Latn`, `hin_Deva`.
- **Alignement** : clé `(link, question_number)` ; vérifié, pas supposé.
- **Échantillonnage** : 400 items, un par passage FLORES, graine 20270104.
- **Conditions** : A preuve intacte · B phrases de preuve supprimées · C substitution
  neutre (phrases de même longueur tirées d'un autre passage, même langue). C contrôle
  l'explication « le passage est devenu court ou incohérent » et n'entre pas dans
  l'analyse principale.
- **Construction de B** : suppression des phrases dont le recouvrement lexical avec
  la réponse dorée est ≥ 0,5 ; item retenu si le recouvrement résiduel ≤ 0,25.
- **Unité d'analyse** : l'item, avec ses 5 langues appariées.

La construction de B est un proxy automatique. Elle ne garantit pas l'absence de
réponse. Le vocabulaire employé dans l'article sera « evidence-deleted », jamais
« unanswerable », sauf si la validation humaine de §8 le justifie.

## 4. Modèles : deux paliers, décidés par l'accès au calcul

Le palier n'est **pas** un choix scientifique, c'est une contrainte de matériel.
Il est consigné ici pour être décidé une fois, avant les runs, et non après avoir
vu les résultats.

| | Palier A — local | Palier B — GPU |
|---|---|---|
| Matériel | MacBook Air M3, 16 Go, bf16 | A100 (PlaFRIM / Jean Zay), bf16 |
| Plafond de taille | ~4 B (8 Go de poids) | ~8 B (16 Go de poids) |
| Précision | bf16, non quantifié | bf16, non quantifié |
| Items | 400 échantillonnés → ~171 valides | tous les 900 → ~380 valides attendus |
| Nombre de modèles | 3 | 3 (dont au moins un non-Qwen) |
| Ce que le palier permet de dire | « petits modèles ouverts » | « modèles multilingues de taille courante » |

**Règle de rédaction** : les résultats sont rapportés **par palier**. Aucune
conclusion obtenue au palier A n'est présentée comme valable au palier B, et
inversement. Si seul le palier A est réalisable, l'article le dit dans son titre de
section et dans ses limites, et ne parle pas « des LLM multilingues » au sens général.

**Ce qui n'est pas figé ici** : la liste exacte des modèles. Elle sera arrêtée à
l'ouverture du palier, avec révisions épinglées, licences vérifiées, et au moins
trois familles ou tailles distinctes. Le seul engagement est : modèles ouverts,
non quantifiés, révisions figées, au moins un modèle non-Qwen.

Modèles candidats au palier A : Qwen2.5-1.5B-Instruct (Apache-2.0),
Qwen3-4B-Instruct-2507 (Apache-2.0), Phi-4-mini-instruct (MIT). Tous vérifiés
accessibles, non restreints, et tenant en bf16 sur 16 Go.

## 5. Mesures

**Primaires**

1. **Dispersion inter-langues** : pour l'item *i*, moyenne des écarts absolus deux à
   deux entre les confiances des cinq langues (différence moyenne de Gini).
   Rapportée (a) sur tous les items, (b) restreinte aux items corrects dans toutes
   les langues. Le second cas est le test propre de H2.
2. **Saturation de la confiance** : distribution de la probabilité de l'option
   choisie (part au-dessus de 0,9 / 0,99 / 0,999), masse sur les lettres candidates.
   Résultat descriptif **primaire**, pas un détail technique.
3. **Risque sélectif à couverture appariée** (0,5 / 0,7 / 0,9), score = marge
   top-1 − top-2, plus l'AURC.
4. **Abstention sous condition B** : taux de choix de l'option d'abstention, taux de
   réponses non soutenues confiantes (> 0,9), AUROC de détection A vs B.

**Secondaires**

ECE 15 bins (+ 10, 20 et à masse égale), Brier, NLL de l'option dorée, précision par
langue, accord de réponse entre langues, effet de la température globale et par
langue sur ECE et sur les courbes risque-couverture.

## 6. Analyse statistique

- Bootstrap apparié sur les **items**, 5 000 rééchantillonnages, IC à 95 %.
- McNemar exact pour les comparaisons de précision entre deux langues.
- Holm sur les 10 comparaisons deux à deux entre les 5 langues.
- Régression logistique de l'erreur avec indicatrices de langue et erreurs groupées
  par item.
- Seuil d'interprétation : un écart n'est commenté que si son IC exclut zéro **et**
  qu'il survit à Holm.

### 6.1 Analyse de puissance

Reproductible par `python3 scripts/power_analysis.py`, dont les hypothèses sont
reproduites ici pour qu'un relecteur puisse refaire le calcul sans lire le code.

| Paramètre | Valeur retenue | Pourquoi |
|---|---|---|
| Test | McNemar apparié sur les items | les mêmes items sont posés dans chaque langue ; seul un test apparié exploite cette structure et reste valide quand la difficulté des items varie |
| Hypothèses testées | H0 : P(correct en A, faux en B) = P(faux en A, correct en B) | formulation standard du McNemar |
| Calcul de puissance | approximation normale de Connor (1987) : Φ((δ√n − z·√π)/√(π − δ²)) | le test exact n'a pas de forme fermée pour la puissance ; l'approximation est fiable pour n ≥ 100 |
| α | 0,05 bilatéral | convention |
| α après correction | 0,005 (Holm sur 10 comparaisons) | 5 langues → C(5,2) = 10 comparaisons deux à deux |
| Puissance visée | 0,80 | convention |
| Taux de discordance π | 0,10 à 0,40, scénario central 0,20 | **hypothèse, non mesure** — voir ci-dessous |
| Effet δ | écart de précision entre deux langues, en points | |

**D'où vient π.** De nulle part : aucune mesure exploitable n'existe. La session
précédente avait lancé un seul modèle sur 59 items d'arabe, avec une discordance
élevée, mais les sorties ont été perdues avec le sandbox. π = 0,20 est donc un
scénario central prudent, et la plage 0,10–0,40 couvre les cas favorables et
défavorables. **π sera remplacé par la valeur mesurée sur le pilote** (50 items par
langue, premier modèle du palier A) avant le run principal ; le tableau sera
recalculé et la valeur mesurée publiée dans l'article. Si la discordance mesurée
dépasse 0,40, le tableau est étendu — α et la puissance visée ne bougent pas.

**Limite de l'approximation.** Elle ignore la corrélation entre items d'un même
passage. Elle est faible ici : un seul item est retenu par passage FLORES. La
corrélation entre langues, elle, est précisément ce que l'appariement exploite.

| n items | discordance π | plus petit δ détectable (α = 0,05) | après Holm/10 |
|---|---|---|---|
| 171 | 10 % | 6,7 pts | 8,7 pts |
| 171 | 20 % | 9,5 pts | 12,4 pts |
| 171 | 30 % | 11,7 pts | 15,1 pts |
| 171 | 40 % | 13,5 pts | 17,5 pts |
| 380 | 20 % | 6,4 pts | 8,3 pts |
| 855 | 20 % | 4,3 pts | 5,6 pts |

Conséquence assumée : au palier A, seuls les écarts de précision **supérieurs à
~10 points** sont détectables. Les écarts plus fins seront rapportés avec leur
intervalle et **ne seront pas interprétés comme des absences d'effet**. C'est un
argument explicite en faveur du palier B.

## 7. Règles de décision

| Hypothèse | Soutenue si | Non soutenue si |
|---|---|---|
| H1 | au moins une paire de langues diffère en ECE, IC excluant zéro, après Holm | tous les IC contiennent zéro |
| H2 | dispersion conditionnelle (correct partout) > 0, IC excluant zéro | IC contient zéro |
| H3 | écart de risque à couverture appariée significatif après Holm | sinon |
| H4 | taux d'abstention diffèrent entre langues (test apparié) | sinon |
| H5 | ordre par ECE ≠ ordre par dispersion, **ou** recalibration ne réduit pas la dispersion | ordres identiques et dispersion réduite |

### 7.1 Seuils figés

Ces quatre valeurs sont **gelées le 2026-12-13, avant tout run du palier A**. Elles
ne sont pas des résultats : elles ont été fixées sur la base de la construction des
données, avant de voir la moindre sortie de modèle.

| Seuil | Valeur | Où il s'applique | Si le seuil n'est pas atteint |
|---|---|---|---|
| Accord inter-annotateur | κ ≥ 0,60 | annotation de la condition B (§8) | la condition B n'est pas décrite comme « sans réponse » ; analyse restreinte au sous-ensemble à fuite nulle |
| Fuite résiduelle maximale | ≤ 0,25 | éligibilité d'un item à la construction | l'item est écarté du benchmark |
| Couverture appariée principale | 0,80 | comparaison de risque sélectif entre langues (H3) | rien à faire : c'est la couverture à laquelle H3 est évaluée |
| Couvertures secondaires | 0,50 / 0,70 / 0,90 | courbes risque-couverture | rapportées, non testées |

**Toute modification de ces seuils après le gel est une déviation** : elle est
consignée en §12 avec sa date et sa raison, et l'article précise quelles analyses
précèdent et suivent le changement. Un seuil déplacé après avoir vu les résultats
transforme un test confirmatoire en analyse exploratoire, et sera présenté comme tel.

L'empreinte de la version gelée est dans `PREREGISTRATION.sha256` (le fichier ne
peut pas contenir sa propre empreinte).

Une hypothèse non soutenue est **publiée comme non soutenue**. Aucune hypothèse ne
sera reformulée après avoir vu les résultats ; une question nouvelle issue des
données ira dans une section explicitement étiquetée « exploratoire ».

## 8. Validation humaine (condition B)

- Échantillon stratifié de 200 items de condition B (interface
  `data/annotation_interface.html`, protocole `data/annotation_protocol.md`).
- **Plan C** (deux annotateurs indépendants) si un second annotateur est disponible,
  sinon **plan B** (annotation par l'auteur, avec passe de contrôle à 48 h
  d'intervalle pour mesurer l'accord intra-annotateur).
- Accord inter-annotateur rapporté (kappa de Cohen).
- Règle : si kappa < 0,6, la condition B n'est pas décrite comme « sans réponse » ;
  l'analyse principale est restreinte au sous-ensemble à fuite nulle et l'article
  le dit.
- Aucune annotation humaine ne sera simulée ni estimée.

## 9. Exclusions et arrêts

- Items dont les options sont vides ou dupliquées : exclus (constat : 10 items de
  Belebele).
- Paires (item, langue) sans phrase supprimée : exclues de l'analyse d'abstention.
- Un run interrompu est conservé et journalisé ; il n'est jamais remplacé
  silencieusement.
- Arrêt d'un palier si le temps de calcul dépasse le double de l'estimation du pilote.

## 10. Ce qui constituerait un échec, et sera rapporté comme tel

1. Dispersion nulle une fois la réponse conditionnée.
2. Écarts de risque non significatifs.
3. Recalibration modifiant le risque (ce qui contredirait la proposition).
4. Impossibilité de valider la condition B.

Un article rapportant 1–4 honnêtement reste publiable ; un article qui les masque
ne l'est pas.

## 11. Exploratoire (non pré-enregistré)

Effet de la longueur du prompt, effet de la script/typologie, comparaison
verbalisée vs logits, sous-ensembles de langues, sensibilité au nombre de bins.
Ces analyses seront étiquetées comme exploratoires et ne porteront aucune
conclusion principale.

## 12. Journal des déviations

| Date | Déviation | Raison |
|---|---|---|
| — | — | — |
