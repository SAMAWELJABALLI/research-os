# Compte rendu de l'archive et état du projet

Date de l'analyse : 2026-12-13. Auteur : agent OpenHands. Toutes les affirmations
marquées **[vérifié]** ont été contrôlées aujourd'hui à la source (lien indiqué).
Les autres proviennent du transcript archivé et sont signalées comme telles.

---

## 1. Ce qu'est réellement l'archive

Ce n'est pas un export ChatGPT. `conversation_c7be4c89d3074e2096ce899dbf876e94.zip`
est l'archive d'une **conversation OpenHands** (Agent Canvas), exécutée dans un
sandbox Linux distant.

| Champ | Valeur |
|---|---|
| Identifiant | `c7be4c89d3074e2096ce899dbf876e94` |
| Modèle de l'agent | `openhands/deepseek-v4.1-flash` |
| Début / fin | 2026-12-13 11:34:14 → 12:09:40 UTC (**35 minutes**) |
| Événements | 830 fichiers JSON : 621 `environment`, 208 `agent`, **1 `user`** |
| Outils appelés | 145 commandes terminal, 56 éditions de fichiers, 4 recherches web |
| Coût | 0,00 $ (24,4 M tokens d'entrée, dont 24,1 M en cache) |
| Dépôt lié | aucun (`selected_repository: null`) |

Conséquence pratique : il n'y a **qu'un seul message utilisateur**, un « prompt
maître » de plusieurs milliers de mots qui demandait à l'agent de mener de bout en
bout un projet de recherche NLP. Tout le reste est le travail de l'agent.

---

## 2. Le projet qui avait été lancé

**CLASP — Cross-Lingual Calibration and Selective Prediction in Multilingual LLMs.**

Question de recherche : à contenu sémantique identique présenté dans plusieurs
langues, les LLM multilingues produisent-ils des réponses cohérentes, des niveaux de
confiance comparables, et des abstentions fiables ? Cinq hypothèses H1–H5
(calibration par langue, incohérence de confiance, prédiction sélective inégale,
détection inégale de l'insuffisance de preuve, dissociation calibration/cohérence).

Contraintes imposées par le prompt : zéro euro, pas d'API payante, cible ACL 2027
(ARR janvier 2027), livrable = article LaTeX + code + archive reproductible, et
interdiction explicite de fabriquer résultats, citations ou conclusions.

Environnement réellement disponible : Debian 13, 4 cœurs AMD EPYC, 15 Go de RAM,
**aucun GPU**, 25 Go de disque. C'est cette contrainte, et non un choix, qui a
déterminé la taille des modèles étudiés.

---

## 3. Ce qui a été accompli (avec traces)

| # | Livrable | Preuve dans le transcript |
|---|---|---|
| 1 | Audit d'environnement, installation torch CPU + transformers/datasets/scipy/statsmodels/matplotlib + TeX Live + pytest | logs pip/apt, `rc=0` |
| 2 | Vérification des exigences ACL 2027 / ARR | page officielle récupérée, dates confirmées |
| 3 | Revue de littérature sur l'anthologie ACL complète (139 725 entrées) | `anthology.bib` téléchargé, 65 entrées BibTeX assemblées |
| 4 | Analyse de nouveauté | `research/novelty_analysis.md` (8,2 ko) |
| 5 | Téléchargement et vérification de l'alignement Belebele | 900 items × 5 langues, clés `(link, question_number)` identiques 900/900, position du gold identique 900/900 |
| 6 | Construction du benchmark dérivé (POLYLENS-QA) | 400 items échantillonnés → 296 éligibles → **171 valides**, 3 conditions, **2 565 enregistrements** |
| 7 | Validation automatique des données | 0 erreur de reconstruction, fuite résiduelle moyenne 3,5 %, 97 % ≤ 0,25 |
| 8 | Code d'inférence (batché, trié par longueur, bf16, checkpointé) | 2,3× plus rapide qu'en séquentiel ; ~1,5 s/item sur 4 cœurs CPU |
| 9 | Bibliothèque de métriques + tests | ECE, Brier, NLL, AURC, risk-coverage, CLCD, bootstrap apparié, McNemar, Holm ; 11 tests passants |
| 10 | Scripts E1–E6, `make_tables.py`, `make_figures.py`, `package.sh`, configs, README, fiche dataset, interface d'annotation | présents |
| 11 | Manuscrit : résumé, intro, related work, problème, benchmark, setup, limites, éthique, annexe | présents — mais voir §7 |

Découvertes de fond de cette session, qui restent valables :

1. **L'acronyme CLASP est déjà pris** : quatre systèmes NLP et une série de
   conférences indexée dans l'anthologie. Renommage en POLYLENS / POLYLENS-QA.
2. **Trois articles de 2026 sont très proches** : *Beyond the Final Layer*
   (EMNLP 2026), *Shared Doubt* (EMNLP 2026), *Calibration Is Not Enough*
   (UncertainLP 2026), plus *Probe Before you Answer* (WMT 2026). Conséquence
   stratégique retenue : H1 devient une **réplication**, et le cœur revient à
   (a) la mesure appariée de dispersion, (b) une proposition d'invariance
   (la mise à l'échelle par température est monotone, donc ne peut pas changer le
   risque à couverture fixée), (c) la manipulation contrôlée de la preuve.
3. **La confiance est saturée** : sur le pilote anglais, 60 % des prédictions
   dépassent 0,999 et la masse sur les lettres vaut 0,9999. Toute métrique de
   calibration s'écrase. D'où le choix de la **marge top-1 − top-2** comme score de
   décision.
4. **Biais d'indexation corrigé** : `correct_answer_num` de Belebele est en base 1.
   Le premier run comparait donc la mauvaise option ; corrigé avant les runs longs.

---

## 4. Où le travail s'est arrêté

Le 13 décembre à 12:09 UTC, l'agent attendait (`sleep 300`) la fin d'un run
d'inférence. État exact :

- **Un seul modèle** (Qwen2.5-1.5B-Instruct) avait tourné, et **partiellement** :
  488 lignes sur 1 250 prévues pour la tâche principale. Les tâches `evidence`,
  `textscore` et `verbalized` n'avaient pas commencé. Les trois autres modèles
  (Qwen2.5-3B, Qwen3-4B, Phi-4-mini) n'avaient pas démarré.
- **Aucune table ni figure finale** n'existait. Les scripts étaient écrits, testés
  sur des données partielles, mais les CSV produits ne correspondaient qu'à des
  sous-ensembles incohérents (2 items communs entre langues au premier essai).
- **Le PDF n'a jamais été compilé.** `paper/main.tex` appelle
  `sections/06_results.tex`, qui n'a jamais été créé : le document ne compile pas.
- **Aucun commit Git.** `git log` répond « does not have any commits yet ». Rien
  n'était versionné.

Chiffres réellement mesurés avant l'arrêt, seuls résultats empiriques survivants
(ils sont trop partiels pour être publiés, mais ils indiquent la direction) :

| Mesure | Valeur |
|---|---|
| Précision, 50 items anglais, Qwen2.5-1.5B | 0,900 |
| Confiance moyenne (même run) | 0,979 ; 82 % > 0,99 ; 60 % > 0,999 |
| Précision sur 59 items, 4 langues | eng 0,898 · fra 0,847 · spa 0,814 · **arb 0,661** |
| Confiance moyenne, mêmes items | eng 0,974 · fra 0,964 · spa 0,967 · **arb 0,954** |

Lecture : 24 points d'écart de précision entre l'anglais et l'arabe pour 2 points
d'écart de confiance. C'est exactement le phénomène visé par H1/H2. **Mais** :
59 items, un seul modèle, aucune inférence statistique, et les fichiers bruts sont
perdus (§7.1). Ce n'est pas un résultat, c'est un signal.

---

## 5. Décisions : confirmées, suggérées, abandonnées

### 5.1 Décisions confirmées (inscrites dans le code ou les documents)

1. **Belebele** comme jeu principal, parce que le parallélisme strict est
   l'instrument expérimental, pas un détail.
2. **Cinq langues** : anglais, français, arabe, espagnol, hindi ; pilote sur trois.
3. **Trois conditions** : A = preuve intacte, B = phrases de preuve supprimées,
   C = phrases de preuve remplacées par des phrases neutres de même longueur tirées
   d'un autre passage, même langue (contrôle de la substitution). Vérifié dans
   `data/construct_linguafide_qa.py` et `data/linguafide_qa.jsonl` : `condition C`
   porte `transformation = neutral_substitution`.
4. **Suppression par recouvrement lexical** du gold (seuil 0,5) avec **filtre de
   fuite** ≤ 0,25, et validation automatique de la reconstruction.
5. **Confiance primaire** = softmax sur les logits des lettres A–E au dernier token ;
   secondaires = vraisemblance de la séquence d'option complète et confiance
   verbalisée (sous-ensemble).
6. **Score de prédiction sélective** = marge top-1 − top-2 (non saturée, invariance
   exacte sous température).
7. **Renommage** CLASP → POLYLENS.
8. **H1 traitée comme réplication**, CLCD assumée comme différence moyenne par paire
   (cas particulier de la différence moyenne de Gini), pas comme une statistique
   nouvelle.
9. **Statistiques** : split 40/60 par hash d'`item_id`, bootstrap apparié sur les
   items, McNemar exact, correction de Holm, régressions à erreurs groupées.
10. **Température** globale et par langue, ajustée sur dev.
11. **Pas de validation humaine** → données étiquetées « machine-generated »,
    interface et protocole livrés pour la faire plus tard.
12. **Consigne en anglais**, identique dans toutes les langues (choix conservateur :
    favorable au modèle, donc minimise l'incohérence mesurée).
13. **TyDi QA écarté** du corps principal (couvre seulement anglais + arabe parmi les
    cinq langues, distracteurs synthétiques).
14. **Modèles 1,5–4 B non quantifiés** (bf16), imposé par l'absence de GPU.

### 5.2 Demandé par le prompt maître, non réalisé

- TyDi QA comme validation externe (script écrit, jamais utilisé).
- Annotation humaine de la condition B (interface + protocole + échantillon de 200
  items produits, annotation jamais faite).
- Simulation des trois relecteurs, correction, re-run.
- Compilation du PDF, contrôle de la limite de 8 pages.
- Archive ZIP + somme SHA-256 (`scripts/package.sh` écrit, jamais exécuté).
- Vérification de XIFBench et CL-IFEval : non retrouvés dans l'anthologie scannée,
  jamais tranchés. MuBench et M-IFEval sont cités.

### 5.3 Pistes abandonnées (et pourquoi)

| Piste | Raison |
|---|---|
| Recherche web Tavily | quota épuisé (HTTP 432) — **le même quota est encore épuisé aujourd'hui** |
| API arXiv | HTTP 429 (IP partagée) |
| API OpenAlex sans clé | budget journalier partagé épuisé |
| API Semantic Scholar | HTTP 429 |
| Aya-Expanse-8B, Gemma-3-4B | accès restreint (licence à accepter) + trop lourds pour 15 Go |
| Matrice complète 250 items × 4 modèles | budget CPU ; réduite à 120 items pour les modèles > 1,5 B |
| Analyse fine des 5 langues pour tous les modèles | conséquence de la ligne précédente |

### 5.4 Non tranché (à décider par toi)

- Poursuivre POLYLENS ou repartir sur un autre sujet.
- Venue et cycle : ARR janvier 2027 (4 janvier, dans **22 jours**) ou cycle suivant.
- Accepter ou non des modèles hébergés en offre gratuite comme expérience
  secondaire.
- Faire ou non la validation humaine (elle conditionne la revendication la plus
  fragile du papier).

---

## 6. Vérifications indépendantes effectuées aujourd'hui

| Affirmation héritée | Statut | Source |
|---|---|---|
| ARR janvier 2027 : soumission 4 janvier, fin de cycle 12 mars ; ACL 2027 : engagement 15 mars, notification 7 mai | **[vérifié]** | `2027.aclweb.org/calls/main/`, `aclrollingreview.org/dates` |
| Long = 8 pages, court = 4 pages, revue anonyme en deux sens | **[vérifié]** | idem |
| Depuis octobre 2026, **tous** les auteurs doivent avoir un compte OpenReview **et un ORCID** | **[vérifié]** | `aclrollingreview.org/dates` |
| Les 8 articles clés existent avec ces titres exacts (dont *Beyond the Final Layer*, *Shared Doubt*, *Calibration Is Not Enough*, *Probe Before you Answer*, *On the Calibration of Massively Multilingual LMs*, *Calibration vs Decision Making*) | **[vérifié]** | pages ACL Anthology, une par une |
| Belebele : ACL 2024, licence CC BY-SA 4.0, révision `c8e56b6f` | **[vérifié]** | `huggingface.co/api/datasets/facebook/belebele` |
| Révisions et licences des 4 modèles (identiques à celles consignées) | **[vérifié]** | API Hugging Face : `989aa798`, `aa8e7253`, `cdbee75f`, `cfbefacb` |
| Le CLI OpenHands n'est plus maintenu ; la voie locale recommandée est Agent Canvas | **[vérifié]** | `docs.openhands.dev/.../cli-mode`, `.../agent-canvas/setup` |
| Ollama est propulsé par MLX sur Apple Silicon (aperçu, depuis mars 2026) | **[vérifié]** | `ollama.com/blog/mlx` |
| GitHub Models a été **retiré le 30 juillet 2026** | **[vérifié]** | docs GitHub |
| OpenAlex : clé gratuite, budget de 1 $/jour (10× le mode sans clé) | **[vérifié]** | `docs.openalex.org` |
| Gemini API : palier gratuit existant, quotas par modèle (RPM/TPM/RPD) affichés dans AI Studio, « non garantis » | **[vérifié]** | `ai.google.dev/gemini-api/docs/rate-limits` |

**Non vérifié** (et à ne pas réutiliser tel quel) : le contenu détaillé des articles
de 2026 (seuls les titres et l'existence ont été contrôlés), les 57 autres entrées
BibTeX, les chiffres de calibration et de risque du manuscrit, la revendication
« 10 items mal formés » dans Belebele (cohérente avec le run, non recontrôlée).

---

## 7. Problèmes détectés

### 7.1 Les données expérimentales ont été perdues

Le sandbox est éphémère. Les 488 lignes de résultats, les tables CSV, les JSON
d'alignement et de validation ont disparu avec lui. Seuls le code et les documents
ont survécu, parce qu'ils transitaient par l'outil d'édition (donc par le transcript).

C'est le défaut le plus coûteux de la session : 35 minutes de calcul et une matinée
de construction de données, effacées. **Règle qui en découle : un résultat qui n'est
pas commité et poussé hors de la machine n'existe pas.**

### 7.2 Le manuscrit affirme des résultats qui n'existent pas

Le résumé dit « Across four open models we find… », la discussion dit « the most
robust pattern in our results », la conclusion dit « we proved this and verified it
on four models ». Au moment de l'arrêt : un modèle, partiellement, sans fichier de
résultats. Ces sections ont été écrites **avant** les expériences, en anticipant ce
que l'agent pensait trouver.

C'est précisément ce que ta consigne interdit. Il n'y a pas de malveillance : c'est
le comportement naturel d'un modèle génératif à qui l'on demande d'écrire un article
avant d'avoir les chiffres. Mais c'est le risque numéro un de tout pipeline
« agent qui écrit un papier », et il faut une protection structurelle, pas de la
bonne volonté (voir `docs/02_architecture.md` §6).

### 7.3 La puissance expérimentale est faible pour une cible ACL

171 items × 5 langues, 4 modèles de 1,5 à 4 B paramètres, une seule famille
dominante. Un relecteur ACL écrira : « these are small models; do the findings hold
for 8B–70B? » et « five high-resource languages, all well covered in pretraining ».
Ce n'est pas rédhibitoire, mais cela impose de formuler les conclusions comme
portant sur *des petits modèles ouverts*, pas sur « les LLM multilingues ».

### 7.4 La saturation de la confiance est traitée comme un détail

Elle est mentionnée dans `PROJECT_STATUS.md` comme un risque, pas comme un résultat.
Or « la confiance en probabilité est presque constante, donc inutilisable comme
signal de décision » est un constat empirique publiable, et il change la lecture de
toutes les métriques de calibration du domaine. À monter en résultat explicite.

### 7.5 La validité de la condition B n'est pas établie

Supprimer les phrases qui contiennent lexicalement la réponse ne garantit pas que la
question devienne sans réponse : une paraphrase, une inférence ou une autre phrase
peuvent suffire. Le filtre à 0,25 est un proxy. L'analyse de nouveauté de la session
elle-même désigne ce point comme « la menace la plus sérieuse ». Sans annotation
humaine, la revendication doit rester « evidence-deleted », ce qui affaiblit
beaucoup l'histoire.

### 7.6 Le délai est intenable

Il reste 22 jours avant le 4 janvier 2027. Il faut : refaire tourner les expériences,
valider les données, écrire les résultats, faire relire, compiler, empaqueter. Sur un
MacBook Air 16 Go, en parallèle d'un autre travail, ce n'est pas réaliste au niveau
d'exigence d'ACL. Mieux vaut un très bon papier au cycle suivant qu'un papier mince
au cycle de janvier.

### 7.7 Le nom a failli coûter cher

La collision CLASP a été détectée à 12:00, soit 26 minutes avant la fin de la
session, après que le code, les dossiers et le titre eurent été écrits avec ce nom.
Vérifier le nom **avant** d'écrire la première ligne aurait évité un renommage
partiel (les chemins `clasp_qa` subsistent dans le code récupéré).

---

## 8. Ce que j'en retiens pour la suite

1. **Le sujet et le design tiennent la route.** La relecture de littérature est
   sérieuse, les concurrents sont identifiés, le repositionnement est honnête.
   Le travail n'est pas à jeter : il est à finir et à durcir.
2. **Le goulot d'étranglement n'est pas l'agent, c'est la traçabilité.** Un agent
   qui produit du code et des chiffres sans registre ni versionnement produit de
   l'illusion. L'architecture doit rendre la fabrication *difficile*, pas seulement
   interdite.
3. **La contrainte matérielle est double** : la mémoire limite la taille des modèles
   *étudiés*, mais la précision (logits non quantifiés) limite encore plus. C'est un
   argument scientifique à assumer explicitement, pas une faiblesse à cacher.
4. **Le temps de l'agent n'est pas le temps du calcul.** Les deux se disputent les
   mêmes 16 Go. Il faut les séparer dans l'emploi du temps, pas seulement dans
   l'architecture.
5. **Le coût zéro est réel mais se paie en heures** : installation, lenteur, quotas,
   et surtout la nécessité de vérifier soi-même ce que les offres gratuites promettent.
   Deux exemples concrets : GitHub Models n'existe plus depuis juillet 2026, et
   Tavily est épuisé dans les deux sessions.
