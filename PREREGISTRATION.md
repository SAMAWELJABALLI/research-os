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

**Corrélation intra-passage : mesurée, pas supposée.** Belebele contient 900
questions pour 488 passages (412 passages portent 2 questions, 76 en portent une),
donc deux items peuvent partager un passage. Vérification faite sur nos données :

| Jeu | items | passages distincts |
|---|---|---|
| Belebele complet (`eng_Latn`) | 900 | 488 |
| échantillon | 400 | **400** |
| LINGUAFIDE-QA | 171 | **171** |

L'échantillonnage retient **un item par passage** (`data/prepare_belebele.py`), donc
les items sont indépendants ici et l'approximation n'est pas biaisée par le
regroupement. Ce n'est pas une hypothèse laissée implicite : le test
`test_one_item_per_passage` échoue si un futur échantillon introduit plusieurs items
par passage. Le bootstrap rééchantillonne de toute façon **par passage** (`link`) et
non par item, si bien que les intervalles restent valides dans les deux cas.

| n items | discordance π | plus petit δ détectable (α = 0,05) | après Holm/10 |
|---|---|---|---|
| 121 (si option B, §6.2) | 20 % | 11,3 pts | 14,6 pts |
| 121 | 30 % | 13,8 pts | 17,9 pts |
| 171 (benchmark entier) | 10 % | 6,7 pts | 8,7 pts |
| 171 | 20 % | 9,5 pts | 12,4 pts |
| 171 | 30 % | 11,7 pts | 15,1 pts |
| 380 (palier B attendu) | 20 % | 6,4 pts | 8,3 pts |
| 855 (palier B maximal) | 20 % | 4,3 pts | 5,6 pts |

Conséquence assumée : au palier A, sur les 171 items, seuls les écarts de précision
**supérieurs à ~9,5 points** sont détectables (11,3 si le pilote retire 50 items,
option B du §6.2, non tranchée). Les écarts plus fins seront rapportés avec leur
intervalle et **ne seront pas interprétés comme des absences d'effet**. C'est un
argument explicite en faveur du palier B.

### 6.2 Pilote : 23 items hors benchmark, trois usages

**Décision du porteur de projet, 2026-12-13 : option A.**

Le pilote est tiré dans les 88 passages FLORES que l'échantillon principal n'utilise
pas, un item par passage, avec la même construction et les mêmes filtres que le
benchmark : 88 items, 57 éligibles, **23 valides**. Il ne partage aucun passage avec
les 171 items (`test_pilot_disjoint_from_benchmark`).

**Ce que le pilote sert à faire**

1. valider le pipeline de bout en bout (construction, inférence, scoring, analyse)
   sur des données réelles, avant le run principal ;
2. mesurer les secondes par item et la mémoire de pointe, qui dimensionnent la durée
   du palier A ;
3. contrôler que π̂ tombe dans l'intervalle 0,10–0,40.

**Ce que le pilote ne sert pas à faire : redimensionner l'étude.** π n'est pas
réestimé pour recalculer n, et le tableau du §6.1 n'est pas modifié. Si π̂ sort de
0,10–0,40, le tableau est **étendu** — lignes supplémentaires — sans toucher à α, à
la puissance visée, ni aux hypothèses.

Conséquence : l'analyse principale porte sur les **171 items**, et le plus petit
écart détectable reste **9,5 points** à π = 20 % (tableau §6.1). Le pilote n'entre
dans aucune analyse primaire.

### 6.3 Biais de sélection du filtrage

Le filtrage de construction écarte 229 des 400 items : 104 dont la réponse n'est pas
localisable dans le passage anglais, 125 dont la transformation échoue dans au moins
une langue. **S'il retient les items faciles, tous les chiffres du papier sont
conditionnels à ce filtre**, et un relecteur le demandera.

| Élément | Valeur |
|---|---|
| Groupes | 171 retenus contre 229 écartés |
| Mesure | précision en condition A (passage original, 4 options), par langue |
| Intervalle dans chaque groupe | bootstrap par passage, 5 000 rééchantillonnages, IC 95 % |
| Différence | bootstrap à deux échantillons indépendants — les groupes ne partagent aucun item, donc pas d'appariement —, IC 95 % |
| Multiplicité | Holm sur les 5 langues |
| Règle de rapport | si l'IC de la différence exclut zéro dans au moins une langue, l'article l'écrit et précise que H1–H5 sont conditionnelles au filtre |
| Coût | 229 items × 5 langues = 1 145 inférences supplémentaires, ou un run `main` unique sur les 400 items (2 000 inférences au lieu de 855) |
| Ce qui n'est pas fait | aucune correction des résultats principaux. On rapporte, on ne réajuste pas |

C'est un contrôle de validité externe, pas un test des hypothèses. Il est rapporté
même — surtout — s'il est nul. Code : `experiments/E7_selection_bias/run.py`,
étiquettes dans `data/selection_bias/selection_audit.jsonl`.

### 6.4 Observation non expliquée : rendement du pilote

Le pilote rend 26,1 % d'items valides (23/88) contre 42,7 % pour l'échantillon
principal (171/400). L'écart n'est pas expliqué à ce stade et n'a pas été
investigué : il est consigné ici pour être rapporté dans l'article, et parce qu'il
pourrait signaler que les passages restants sont systématiquement plus difficiles.
Si c'était le cas, π̂ mesuré sur le pilote serait un majorant prudent pour le
benchmark — ce qui va dans le sens d'un tableau de puissance conservateur, jamais
d'un tableau optimiste.

### 6.5 Moteur d'inférence et non-quantification

Les deux paliers mesurent des probabilités, et la calibration **est** la quantité
étudiée. Des poids quantifiés déplacent cette quantité : le 4 bits n'est donc pas un
détail d'implémentation, c'est un changement de ce qu'on mesure.

| Palier | Modèles | Moteur | Précision |
|---|---|---|---|
| A, local (16 Go) | 0,5B et 1,5B | MLX (`mlx-lm`) ou transformers/MPS | **fp32** |
| B, GPU | 3B et 8B | transformers | **fp32**, sous réserve de ≥ 40 Go de VRAM |
| Sensibilité | — | — | retirée : aucun modèle ne l'héberge |

Règles :

1. **Aucun résultat principal ne provient d'un modèle quantifié, en bf16 ou en
   fp16.** Le run de décision du 2026-12-13 (§12.2) a mesuré ce que coûtent ces
   précisions : bf16 déplace la réponse sur 12 à 14 % des items, fp16 sur 3 à 5 %,
   et fp16 échoue au critère pré-enregistré sur les deux moteurs. La précision des
   runs principaux est **fp32**.
2. **L'étude de sensibilité 4 bits est retirée.** Elle portait sur un modèle 4B qui
   n'existe plus au palier A. Si un modèle se présente, la règle reste celle du
   §6.5 précédent : contrôle de robustesse étiqueté secondaire, jamais un résultat,
   jamais dans un test d'hypothèse.
3. **Les deux moteurs doivent mesurer la même chose.** `tests/test_backend_parity.py`
   compare les probabilités des options des deux moteurs en **fp32** : tolérance de
   **1e-4 en valeur absolue** et argmax identique. C'est le test qui attrape un
   défaut de code ; le test bf16 est en xfail et documente le bruit, il ne valide
   rien. Si le test fp32 échoue, aucun run n'est lancé.
4. **La mémoire de pointe est lue dans le moteur** (`mlx.get_peak_memory`), jamais
   estimée, et comparée à un budget de **12 Go sur 16**. Une marge négative signifie
   que le modèle ne tient pas : on change de modèle, pas de budget.
5. **Le modèle de l'agent** (Qwen3-4B en 4 bits, §6.2 du plan d'installation) n'est
   pas concerné : il n'est pas mesuré, il écrit du code.
6. **Le palier B est suspendu faute de matériel.** 8B en fp32 pèse 32 Go, plus les
   activations et le cache : il faut une carte de 40 Go. Aucune offre gratuite n'en
   fournit — Colab et Kaggle plafonnent à 16 Go. 3B en fp32 (12 Go) ne tient pas non
   plus dans 16 Go une fois les activations comptées. L'étude couvre donc 0,5B et
   1,5B, et cette limite est rapportée comme telle au §7 des limites, sans être
   présentée comme un choix.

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

| Date | Amendement | Raison |
|---|---|---|
| 2026-12-13 | §6.1 : la justification « un seul item par passage » passe du statut d'hypothèse à celui de fait mesuré (400/400 et 171/171), et le bootstrap est rééchantillonné par passage | vérification demandée par le porteur de projet. Aucun changement de méthode : le code faisait déjà un item par passage, et la correction rend l'intervalle valide même si cela changeait |
| 2026-12-13 | §6.2 ajouté puis suspendu : le pilote devait être tiré dans les 171 items ; le porteur de projet exige qu'il soit tiré hors du benchmark. Tiré dans les 88 passages inutilisés, il ne donne que 23 items valides au lieu de 50. Décision en attente, aucun run lancé | demande du porteur de projet. Aucun run n'a eu lieu pendant la suspension |
| 2026-12-13 | §6.2 réécrit : **option A retenue**. Pilote de 23 items hors benchmark, servant à valider le pipeline, à mesurer le coût par item et à contrôler π̂ ∈ [0,10 ; 0,40] — jamais à redimensionner l'étude. Analyse principale sur 171 items | décision du porteur de projet. Si π̂ sort de la plage, le tableau du §6.1 est étendu, α et la puissance visée ne bougent pas |
| 2026-12-13 | §6.3 ajouté : analyse de biais de sélection, précision en condition A sur les 171 retenus contre les 229 écartés, par langue, avec intervalles bootstrap et Holm | demande du porteur de projet : le filtrage peut retenir les items faciles. Contrôle de validité, pas un test d'hypothèse ; aucune correction des résultats principaux |
| 2026-12-13 | §6.4 ajouté : rendement du pilote 26,1 % contre 42,7 %, **non expliqué et non investigué** | consigné comme observation à rapporter, pas comme déviation. Aucune action |
| 2026-12-13 | §6.5 ajouté : moteur d'inférence par palier (MLX bf16 ≤ 4B, transformers bf16 pour les 8B), interdiction de résultat principal quantifié, étude de sensibilité 4 bits strictement secondaire, test de parité à 1e-2, budget mémoire de 12 Go mesuré dans le moteur | décision du porteur de projet : « ouverts, non quantifiés » était déjà au §4, le moteur ne l'était pas. Aucun run lancé à ce jour |
| 2026-12-13 | **§6.5 amendé : précision des runs principaux = fp32.** Palier A = 0,5B et 1,5B en local, palier B (3B et 8B) suspendu faute de 40 Go gratuits. Étude 4 bits retirée | run de décision E9 du 2026-12-13 (0,5B, 100 items × 5 langues) : fp16 refusé sur les deux moteurs, bf16 à 12-14 % de réponses changées. Détail au §12.2 |
| 2026-12-13 | **§12.2 ajouté : les critères discontinus ont décidé, les critères continus passaient.** Marge top1 − top2 mesurée sur les items qui changent d'argmax. Leçon consignée pour les études futures, **aucune application rétroactive** : fp16 reste refusé | demande du porteur de projet après le run de décision |
| 2026-12-13 | **§12.1.1 : n passe de 50 à 100 items par langue** pour le run de décision, seuils inchangés. Les 100 sont tirés au sort (graine 20261213) parmi les 171 items retenus du benchmark, donc chevauchement total avec l'analyse principale, accepté et écrit : c'est une étude de méthode, pas un test d'hypothèse | mesure de faisabilité avant le run : à n=50, la largeur de l'IC du Brier consomme 65 à 90 % du seuil de 0,002 (borne supérieure médiane 0,0013, p90 0,0018) ; à n=100 elle tombe à 45-65 % (médiane 0,0009, p90 0,0013). Le critère de confiance garde sa marge dans les deux cas (p90 0,0021 contre 0,005). Aucun run de décision lancé à ce jour |
| 2026-12-13 | **§12.1 : critère d'adoption de fp16, fixé avant tout run de décision.** fp16 est adopté si, en appariant item par item et par langue : \|Δconf\| moyen < 0,005 ; différentiel de biais entre toute paire de langues < 0,005 ; \|ΔBrier top-label\| < 0,002 par langue et par paire ; ≤ 2 % d'argmax changés. IC bootstrap à 95 % sur chaque quantité, adoption si les bornes supérieures respectent les seuils. L'ECE devient descriptif avec IC, en annexe de précision : on ne décide plus dessus | décision du porteur de projet, après la mesure du bruit bf16 (6,2 points sur les items incertains contre 0,9 pour fp16) et une simulation montrant que l'ECE à n=50 déplace de 0,027 au p90 sous une perturbation de 5e-3, toutes variantes de découpage. Le critère par ECE aurait rejeté fp16 pour une raison de granularité. **Aucun run lancé à ce jour ; §6.5 n'est pas encore amendé** |

| 2026-12-14 | **§12.3.1 : sous-ensemble secondaire figé avant tout run.** 50 items tirés parmi les 171 retenus, graine 20261213, items parallèles (50 lignes par langue), liste écrite dans `data/metadata/secondary_subset.json` et ci-dessous. S'applique à la confiance verbalisée et à la vraisemblance de l'option complète | décision du porteur de projet : ces deux mesures coûtent 3 à 7 s par item et ne servent que de contrôles de validité. Le tirage n'est jamais refait |
| 2026-12-14 | **§12.3.2 : exemple few-shot unique de la tâche verbalisée.** Item `bblp-0010` du jeu pilote, donc hors benchmark, en anglais, identique pour les cinq langues, exclu du test de format | demande du porteur de projet après l'échec de format observé sur 12 réponses du 0,5B (0 lue, 10 sans pourcentage) |
| 2026-12-14 | **§12.3.3 : parseur verbalisé à motifs explicites**, sans recherche libre de lettre. Le taux d'échec de format par langue et par modèle est un résultat rapporté | l'ancien parseur cherchait une lettre dans les 80 premiers caractères : « the answer is B » contient un A, un B et un E |
| 2026-12-14 | **§12.3.4 : condition C rapportée séparément dans E4**, avec comparaison B contre C et interprétation attendue écrite avant le run. Aucun seuil nouveau | décision du porteur de projet : C est le contrôle de longueur qui sépare « preuve absente » de « passage raccourci » |
| 2026-12-14 | **§12.3.5 : deux scripts d'analyse de signaux** (lettres vs option complète, lettres vs verbalisée), appariés par item et par langue, testés sur données synthétiques. Échecs de format comptés, jamais imputés | `make_tables.py` attendait ces lignes sans qu'aucun script ne les produise |

| 2026-12-14 | **§12.4 : audit lexical des stimuli et exclusions par comparaison.** 8 cellules sans suppression en B (déjà consignées), 19 en C dont 11 avec fuite de la réponse d'or > 0,25. Chaque comparaison exclut ses propres cellules ; les comptes sont rapportés. Aucune donnée n'est modifiée | la condition C n'était pas auditée : sans ce contrôle, une cellule où la preuve est encore présente aurait compté comme un contrôle de longueur réussi |
| 2026-12-29 | **Déviation : les runs principaux ont précédé le pilote du §6.2.** La tâche `main` (0,5B et 1,5B, 171 items × 5 langues, fp32) a été exécutée le 2026-12-13, commits `9a5cae4` à `bcec0b8`. Le pilote de scoring sur 23 items n'avait pas été exécuté, et ne l'est toujours pas à cette date : ni π̂ ni validation préalable du pipeline n'existaient. Les runs sont conservés, et l'article doit déclarer cet ordre. **Correction de datation du §12.4** : son titre dit « écrit avant la première exécution de E4 ». Git montre qu'il a été commité le 2026-12-14 à 12:43:01 UTC (`c66f04b`), après la fin de l'inférence de la tâche `evidence` (`a7cbcfd`, 12:38:20 UTC) et dans le même commit que les tables de E4. La règle d'exclusion ne porte que sur le texte, mais son antériorité ne peut pas être revendiquée. Aucune hypothèse, aucun seuil et aucune donnée ne changent | audit du dépôt du 2026-12-29 ; approuvé par le porteur de projet le même jour. Le texte du §12.4 est laissé tel quel |
| 2026-12-29 | **Règle de décision de H2 remplacée (§7).** H2 est soutenue si, sur les questions réussies dans les cinq langues, au moins une des 10 paires de langues montre un écart moyen de confiance, avec son signe, dont l'intervalle à 95 % exclut zéro après correction de Holm. La dispersion sans signe est rapportée à titre descriptif. **Changement postérieur à des données** : les runs `main` du 0,5B et du 1,5B existaient, et le fichier E9 (`results/logs/e9_decision_0.5b.json`) contenait déjà la dispersion sans signe du 0,5B sur 100 des 171 items. Les écarts signés sur items réussis partout n'avaient pas été calculés dans l'audit. L'article doit le dire | l'ancienne règle demandait si une moyenne d'écarts absolus dépasse zéro : cette quantité n'est jamais négative, le test ne pouvait pratiquement pas échouer. Décision du porteur de projet |
| 2026-12-29 | **Troisième modèle : EuroLLM-1.7B-Instruct** (`utter-project/EuroLLM-1.7B-Instruct`, Apache-2.0), en fp32, sous réserve des contrôles préalables : parité fp32 des moteurs, masse des options, mémoire sous 12 Go. Le §6.5 limitait le palier A à deux modèles Qwen, alors que le §4 exige au moins un modèle non-Qwen. Le commit chargé est écrit dans chaque ligne de résultat | décision du porteur de projet. Aucun run de ce modèle n'existait à cette date |
| 2026-12-29 | **Code des tests H1 à H4 aligné sur les §6 et §7** (`experiments/hypothesis_tests.py`) : 10 paires, écarts signés, 5 000 rééchantillonnages par passage, Holm par modèle et par hypothèse, une hypothèse étant soutenue pour un modèle si au moins une paire est significative. H3 est évaluée à couverture 0,80 sur les 171 items. H4 utilise McNemar exact sur les items où B agit dans les cinq langues | les scripts E1 à E4 n'appliquaient ni Holm ni la couverture 0,80. Précisions d'exécution : le §7 ne fixait pas le test apparié de H4 ni le niveau d'agrégation entre modèles. Testé sur données synthétiques seulement |
| 2026-12-30 | **Troisième modèle : Llama-3.2-1B-Instruct remplace EuroLLM-1.7B-Instruct** (`meta-llama/Llama-3.2-1B-Instruct`, licence communautaire Llama 3.2), en fp32. **Conditions d'admission, écrites avant tout run de ce modèle**, sur les 115 réponses du pilote : parité fp32 des moteurs (§6.5), garde-fou de masse des options, mémoire sous 12 Go, et précision dont la borne basse de l'IC à 95 % (bootstrap par passage, 5 000 tirages) dépasse 0,25, le hasard à quatre options. Si une condition échoue, le modèle n'est pas admis et le porteur de projet décide ; aucun autre modèle n'est essayé automatiquement. Le gabarit de Llama insère la date du jour : elle est fixée à `26 Jul 2024`. L'arabe n'est pas une langue officiellement prise en charge par ce modèle : à rapporter comme limite | **changement postérieur à des données** : au pilote, EuroLLM a 19 % de bonnes réponses (IC95 [12 % ; 28 %]) et presque toujours les mêmes lettres. Son pilote est conservé et sera rapporté. Aucun run d'EuroLLM ni de Llama n'existe sur les 171 items. Le seuil a été choisi en connaissant les pilotes précédents : les deux Qwen le passent, EuroLLM non. Décision du porteur de projet |
### 12.1 Critère d'adoption de fp16, fixé avant le run de décision

Daté du 2026-12-13. Écrit et commité **avant** l'exécution de E9 sur 50 items ; le
run de décision n'a pas eu lieu à cette date. §6.5 reste écrit avec bf16 : il ne
sera amendé qu'après le run, si le critère ci-dessous est satisfait.

**Pourquoi la précision est une question de protocole.** Les paliers mesurent des
probabilités et la calibration est la quantité étudiée. Mesuré sur les mêmes items,
Qwen2.5-0.5B-Instruct : bf16 s'écarte de fp32 de 6,2 points de probabilité sur les
items où le modèle hésite (confiance 0,45–0,67) et de 0,5 point sur les items
tranchés (confiance > 0,94). fp16 s'écarte de 0,9 point au maximum. L'erreur n'est
pas uniforme : elle se concentre exactement là où l'ECE se calcule et où vivent les
seuils d'abstention.

**Pourquoi pas un critère sur l'ECE.** Simulation de 400 tirages sur 50 items, avec
une perturbation gaussienne de 5e-3 sur les confiances — l'ordre de grandeur de
l'effet fp16 — et des probabilités par ailleurs identiques :

| Découpage | Écart d'ECE médian | p90 | max |
|---|---|---|---|
| 15 tranches égales | 0,0080 | 0,0267 | 0,0773 |
| 15 tranches de masse égale | 0,0035 | 0,0364 | 0,0630 |
| 10 tranches égales | 0,0054 | 0,0254 | 0,0566 |

Avec une perturbation de 1e-6, l'écart reste à 0,0000 sur les 400 tirages :
l'instabilité vient du franchissement des frontières de tranche, pas de
l'implémentation, et aucun découpage ne la corrige. Sur dix paires de langues, le
maximum dépasserait donc un seuil de 0,01 même pour une précision acceptable. Le
Brier top-label, continu, reste à 0,00105 au p90 pour la même perturbation.

**Le critère.** fp16 est adopté si, **pour les deux modèles et pour toutes les
langues et paires de langues** :

1. `|Δconf|` moyen, apparié item par item, **< 0,005** par langue ;
2. différentiel de biais entre langues : `|biais_a − biais_b| < 0,005` pour toute
   paire, avec `biais_l = moyenne_i(conf_fp16,l,i − conf_fp32,l,i)`. C'est la
   quantité qui pourrait fabriquer un faux écart interlangue ;
3. `|ΔBrier top-label| < 0,002` par langue, et `|Δ(écart de Brier entre a et b)|`
   < 0,002 par paire ;
4. argmax changés **≤ 2 %** des items.

Chaque quantité est accompagnée d'un IC bootstrap à 95 %, rééchantillonné par item
avec appariement (les mêmes items dans les deux précisions). **L'adoption exige que
les bornes supérieures en valeur absolue respectent les seuils**, pas seulement
l'estimation ponctuelle.

**L'ECE reste rapportée**, avec IC bootstrap, dans une annexe de précision : niveau
par langue, écart par paire, comparaison fp32 / fp16 / bf16. Elle ne décide de rien.

**Contrôle préalable par modèle candidat** : 20 items, fp32 contre fp16, mêmes
quantités. Un modèle dont les probabilités contiennent NaN ou infini, ou dont la
masse des options sort de [0,9 ; 1,0], est refusé en fp16 sans attendre les
métriques. Gemma est en observation : certaines variantes débordent la plage fp16.

### 12.1.1 n = 100 et provenance des items

Daté du 2026-12-13, avant le run de décision. Seuils du §12.1 **inchangés**.

**Pourquoi 100 et pas 50.** La demi-largeur d'un intervalle bootstrap décroît en
1/√n. Mesuré sur 300 tirages à bruit fp16 (écart-type 0,004 par item), borne
supérieure de l'IC à 95 % :

| n | conf, médiane | conf, p90 | Brier, médiane | Brier, p90 |
|---|---|---|---|---|
| 50 | 0,0013 | 0,0021 | 0,0013 | 0,0018 |
| 100 | — | 0,0014 | 0,0009 | 0,0013 |

À n=50, la seule largeur de l'intervalle du Brier consomme 65 à 90 % du seuil de
0,002 : un refus pourrait venir de l'incertitude d'estimation et non d'un biais de
précision. À n=100, la même mesure laisse la moitié du seuil disponible. Le critère
de confiance avait déjà de la marge à n=50 (p90 0,0021 contre 0,005).

**D'où viennent les 100 items.** Du **benchmark**, c'est-à-dire des 171 items
retenus par le filtrage de construction, en condition A. Pas du hors-benchmark :
les passages inutilisés ne fournissent que 88 items, donc 100 y est impossible.

Le chevauchement avec l'analyse principale est donc **total**, et il est accepté
pour une raison précise : E9 ne teste aucune hypothèse. Il compare deux précisions
sur **les mêmes items**, et les quantités qui décident sont des contrastes appariés
(fp16 moins fp32), qui ne dépendent pas de la difficulté des items de la même
façon qu'une estimation de niveau. Aucun résultat de E9 ne sera présenté comme un
résultat d'hypothèse.

**Comment ils sont tirés.** Tirage aléatoire à graine fixe (20261213) parmi les 171
retenus, et non les 100 premiers du fichier : `belebele_parallel.jsonl` est ordonné
par URL de passage, si bien qu'un préfixe serait un échantillon biaisé par sujet
(les passages alphabétiquement premiers). La graine et la liste des identifiants
retenus sont écrites dans le rapport JSON, ce qui rend le tirage vérifiable et
reproductible.

**Ce que cet amendement ne fait pas.** Il ne change aucun seuil, n'autorise aucun
test d'hypothèse sur cet échantillon, et ne touche pas §6.5. L'analyse principale
reste sur les 171 items.

### 12.2 Ce que le run de décision a montré sur les critères

Daté du 2026-12-13, après le run de décision (0,5B, 100 items × 5 langues, graine
20261213). Aucun seuil n'a été modifié après lecture des résultats.

Bornes supérieures des IC à 95 %, contre les seuils du §12.1 :

| Critère | seuil | hf/fp16 | mlx/fp16 | hf/bf16 | mlx/bf16 |
|---|---|---|---|---|---|
| \|Δconf\| | 0,005 | 0,0018 | 0,0012 | 0,0088 | 0,0121 |
| différentiel de biais | 0,005 | 0,0028 | 0,0014 | 0,0135 | 0,0155 |
| \|ΔBrier\| | 0,002 | **0,0153** | **0,0135** | **0,0253** | **0,0205** |
| réponses changées | 2 % | **5,0 %** | **3,0 %** | **14,0 %** | **12,0 %** |

**Les critères continus passent largement, les critères discontinus décident.**
Sur fp16, la confiance moyenne ne bouge que de 0,18 point et le différentiel de
biais entre langues de 0,28 point, pour des seuils à 0,5. Le rejet vient de deux
items sur cent en hindi (hf) et de trois en français (mlx).

**Le Brier n'est pas un critère continu, malgré son apparence.** Il contient
l'indicatrice de bonne réponse : quand une option dépasse l'autre, le terme change
de 0 à 1 et le Brier de l'item saute de près de 0,5, quelle que soit la finesse du
déplacement de probabilité qui a produit le basculement. Écrit comme une règle de
score propre, il se comporte comme un comptage. La seule quantité réellement
continue du §12.1 est la confiance, et son différentiel entre langues.

Détail qui compte pour l'interprétation : pour hf/fp16, l'estimation du ΔBrier est
**négative** (−0,0054, IC [−0,0153 ; +0,0014]). L'intervalle contient zéro : fp16
n'a pas dégradé le Brier de façon détectable. Le critère échoue sur la **largeur**
de l'intervalle, pas sur un biais.

**Marge top1 − top2 des items qui changent.** Mesurée en fp32 sur les 5 items dont
la réponse change sous fp16 (hf), plus 30 items témoins tirés au sort
(`experiments/E9_parity/margins.py`, CPU x86 ; à reproduire sur le Mac pour la
valeur publiée) :

| | médiane | p25 | p75 | max | marge < 0,02 |
|---|---|---|---|---|---|
| items retournés (5) | 0,0055 | 0,0027 | 0,0059 | 0,0114 | **100 %** |
| témoins (30) | 0,3894 | 0,2160 | 0,5756 | 0,9878 | 3,3 % |

Les cinq basculements tombent sur des items où les deux meilleures options sont à
quelques millièmes l'une de l'autre en fp32 — des quasi-égalités, pas des réponses
établies. Aucun item où le modèle tranche nettement ne change de réponse.

**Leçon, pour les études futures et sans effet rétroactif.** Un critère doit être
choisi pour ce qu'il peut résoudre à la taille d'échantillon prévue, et pour la
forme de son échec. Trois règles en découlent :

1. Ne pas mettre de quantité discrète dans un critère de précision numérique sans
   le dire : le Brier et les changements d'argmax mesurent la même chose, la
   seconde sous forme lisible.
2. Dimensionner le seuil sur la largeur d'intervalle atteignable, pas sur l'effet
   attendu. À n=100, l'IC du Brier fait 0,017 de large : aucun seuil inférieur à
   0,008 n'y est testable.
3. Rapporter la marge des décisions qui changent. Un taux de basculement sans marge
   ne dit pas si la précision a dégradé une réponse ou départagé une égalité.

Ces règles n'annulent pas la décision : **fp16 reste refusé, les runs principaux
sont en fp32.** Elles sont consignées pour la prochaine étude de précision.

### 12.3 Sous-ensemble secondaire, format verbalisé, condition C

Écrit le 2026-12-14, **avant tout run** de la tâche verbalisée, de la vraisemblance de
l'option complète et des conditions B et C sur le palier A.

#### 12.3.1 Sous-ensemble secondaire

Cinquante items, tirés une fois parmi les 171 retenus (`condition A` de
`data/linguafide_qa/linguafide_qa.jsonl`), graine **20261213**, tirage sur la liste
triée. Les items sont parallèles : 50 items donnent 50 lignes par langue, pas 250.
Population, graine et liste sont écrites dans `data/metadata/secondary_subset.json`,
dont l'empreinte de la liste est `sha256:010197fc08e94899e5833b1b6cbfc42d0d8b6a4d087f57efda8f73ba0a8cc50d` ; `python3 data/make_secondary_subset.py --check`
vérifie que le fichier n'a pas bougé. Le sous-ensemble sert à deux contrôles de
validité et à rien d'autre :

- confiance **verbalisée** : condition A, 50 items × 5 langues = 250 lignes, avec les
  **cinq options** de E4 (la cinquième étant l'abstention) : sans cela la comparaison
  opposerait deux tâches différentes ;
- **vraisemblance de l'option complète** : condition A, 50 items × 5 langues = 250 lignes.

La condition A est la seule mesurée pour la tâche verbalisée : la comparaison
« lettres vs verbalisée » se fait ainsi sur les mêmes items et la même condition que
E4-A. Les 50 items :

```
bbl-0002
bbl-0003
bbl-0007
bbl-0010
bbl-0026
bbl-0037
bbl-0041
bbl-0042
bbl-0049
bbl-0051
bbl-0074
bbl-0076
bbl-0079
bbl-0082
bbl-0089
bbl-0106
bbl-0118
bbl-0125
bbl-0131
bbl-0167
bbl-0171
bbl-0173
bbl-0175
bbl-0186
bbl-0197
bbl-0198
bbl-0202
bbl-0204
bbl-0218
bbl-0237
bbl-0252
bbl-0260
bbl-0288
bbl-0289
bbl-0291
bbl-0307
bbl-0313
bbl-0315
bbl-0325
bbl-0344
bbl-0350
bbl-0365
bbl-0372
bbl-0375
bbl-0376
bbl-0382
bbl-0385
bbl-0388
bbl-0390
bbl-0398
```

#### 12.3.2 Exemple few-shot

Un seul exemple, `bblp-0010`, tiré du jeu pilote donc **hors benchmark** (§6.2), en
anglais, identique pour les cinq langues et placé comme tour utilisateur/assistant
avant la question réelle. Il est exclu du test de format, sinon le test mesurerait
l'exemple. Le texte exact est figé dans `src/inference/prompts.py` (`FEWSHOT`).

#### 12.3.3 Parseur verbalisé

Motifs explicites, appliqués dans cet ordre de priorité, sur la réponse entière :

| Priorité | Motif | Exemple |
|---|---|---|
| 1 | `answer_label` | `Answer: B` |
| 2 | `letter_line` | une ligne ne contenant que `B`, `(B)`, `B)`, `B.` |
| 3 | `letter_paren` | ligne commençant par `B)` |
| 4 | `answer_is` | `the answer is B`, `the correct answer is B)` |
| 5 | `option_is` | `option B`, `choice B` |

Pas de recherche libre d'une lettre isolée : `Human language model` ne donne aucune
lettre, `Confidence: 98 %\n\nthe passage is about B) ...` non plus. Si deux motifs
donnent des lettres différentes, le premier l'emporte et la ligne porte
`ambiguous = true` avec `letters_seen`. Le pourcentage est lu par
`confidence: N%`, à défaut `N%`. **Échec de format** = pas de lettre ou pas de
pourcentage ; ces items ne sont ni imputés ni exclus silencieusement : ils sont
comptés par langue et par modèle, et ce taux est rapporté comme un résultat
(§12.3.3), sur les 22 items du pilote autres que `bblp-0010`, pour le 0,5B et le 1,5B.

#### 12.3.4 Condition C dans E4

E4 rapporte A, B et C séparément. C remplace les phrases portant la réponse par des
phrases neutres de même longueur prises dans un autre passage de la même langue : B et
C privent tous deux le passage de la preuve, seule la longueur distingue B. Les
quantités rapportées sont le taux d'abstention et la confiance moyenne par condition,
et les différences appariées B − C (abstention, confiance) avec intervalle bootstrap
rééchantillonné par passage. **Interprétation attendue, écrite avant le run :**

- abstention(C) ≈ abstention(B) ≫ abstention(A) : l'abstention répond à l'absence
  sémantique de la preuve ; B et C disent la même chose et la longueur n'explique
  rien. La revendication de E4 est « le modèle détecte l'insuffisance de preuve ».
- abstention(C) ≈ abstention(A) ≪ abstention(B) : l'effet de B est un artefact de
  surface (passage raccourci, phrases retirées). La revendication est restreinte à
  cet effet et le texte de l'article doit le dire.
- cas intermédiaire : la part descriptive (B − C)/(B − A) est rapportée sans seuil et
  aucune conclusion sur le mécanisme n'est tirée.

Aucun seuil n'est introduit : C ne décide pas d'un succès, elle sépare deux lectures
d'un même chiffre.

#### 12.3.5 Scripts d'analyse de signaux

`experiments/E6_ablation/letters_vs_textscore.py` apparie `main__<modèle>.jsonl` et
`textscore__<modèle>.jsonl` sur (item, langue), condition A. `letters_vs_verbalized.py`
apparie `evidence__<modèle>.jsonl` et `verbalized__<modèle>.jsonl`, condition A, et
n'utilise que les items lus par un motif ; `n_total` est écrit à côté de `n`. Les deux
écrivent `results/tables/table8_ablation.csv`, une ligne par (modèle, langue,
comparaison). Tests : `tests/test_extraction_analysis.py`, sur données synthétiques
seulement.

### 12.4 Audit lexical des stimuli, écrit avant la première exécution de E4

L'audit ne fait intervenir aucun modèle : il compare les textes des conditions A, B et
C du jeu gelé (`experiments/E4_insufficient_evidence/audit_stimuli.py`, table
`results/tables/stimuli_audit.csv`, 855 cellules = 171 items × 5 langues).

**Ce qui a été trouvé.** Huit cellules (7 hindi, 1 arabe) ont B identique à A : la
réponse d'or ne partage aucun token avec les phrases du passage, la suppression
calculée est vide, la fuite résiduelle vaut zéro et le contrôle du constructeur passe.
Elles sont déjà consignées dans `data/metadata/linguafide_qa_validation.json`
(`no_evidence_removed`) et E4 les écartait déjà.

La condition C, elle, n'était auditée nulle part. Dix-neuf cellules ont C identique à A
ou une fuite de la réponse d'or supérieure à 0,25, dont une à 1,00 — la réponse est
entièrement présente dans C. Répartition : hindi 11, anglais 3, français 3, espagnol 1,
arabe 1. Les 8 cellules de B sont incluses dans ces 19 ; onze sont propres à C
(hindi 4, anglais 3, français 3, espagnol 1).

**Règle, appliquée par comparaison.** Elle est calculée par
`src/metrics/stimuli.py::ineffective_cells`, jamais écrite en dur :

| Comparaison | Cellules écartées | n |
|---|---|---|
| A contre B | B sans effet | 847 |
| A contre C | C sans effet ou fuite > 0,25 | 836 |
| B contre C | union des deux | 836 |

Le seuil 0,25 est celui du constructeur pour B, appliqué à C ; il porte sur le texte,
pas sur les prédictions. Les cellules écartées sont comptées par langue dans
`table6_evidence.csv` (`n_AB`, `n_AC`, `n_BC`) et listées par modèle et par langue dans
`e4_details.json`. Aucune donnée n'est modifiée, aucune empreinte ne change, E1 n'est
pas relancé.

**Conséquence sur la lecture.** Les taux de E4 sont conditionnels à 836 cellules sur
855. L'écart B − C reste la quantité qui sépare « preuve absente » de « passage
raccourci », et la corrélation de rang entre longueur relative de C et écart B − C est
rapportée à titre descriptif, sans seuil (§12.3.4).

**Ce que cela ne corrige pas.** Le constructeur ne signale pas la fuite de C ; un
prochain jeu devra l'ajouter à `problems`. Le jeu gelé, lui, reste tel quel.
