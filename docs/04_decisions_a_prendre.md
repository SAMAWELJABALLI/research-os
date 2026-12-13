> **Décisions prises le 2026-12-13.** Ce document est conservé comme trace des
> options proposées. Les choix effectifs sont consignés dans `DECISIONS.md`, avec
> leurs conséquences : D1 = continuer le projet, D2 = cycle ARR suivant, D3 = API
> gratuites en robustness check seulement, D4 = demande d'accès GPU en cours (deux
> paliers), D5 = plan C si second annotateur sinon plan B, D6 = 3 modèles / 5
> langues, D7 = autonomie encadrée.

# Décisions à prendre avant d'installer quoi que ce soit

Six décisions. Pour chacune : les options, ma recommandation, et ce que ça change
concrètement. Tu peux répondre en une ligne par numéro.

---

## D1 — Sujet : continuer POLYLENS ou repartir de zéro ?

| Option | Coût | Risque |
|---|---|---|
| **A. Continuer POLYLENS** | ~0 (le design, la revue de littérature, le code et les données sont faits) | le sujet est étroit, et trois articles de 2026 sont proches |
| B. Nouveau sujet | 3 à 6 semaines de littérature et de design | on perd tout l'acquis, et rien ne garantit un meilleur sujet |

**Recommandation : A.** La revue de littérature est sérieuse, le repositionnement
est honnête (H1 en réplication, cœur = mesure appariée + invariance de la
recalibration + manipulation de la preuve), et le code a tourné. Ce qui manque n'est
pas le sujet, c'est la preuve.

---

## D2 — Échéance : ARR janvier 2027 ou cycle suivant ?

| Option | Date | Réalité |
|---|---|---|
| A. ARR janvier 2027 | soumission **4 janvier 2027** (22 jours) | il faudrait installer, refaire tourner, analyser, écrire, relire et empaqueter en trois semaines, sur un portable 16 Go. Techniquement possible au rabais, pas au niveau ACL |
| **B. Cycle suivant** | mi-mars 2027 — **inférence**, dates non publiées | marge pour la validation humaine, un modèle de plus, une vraie relecture |

**Recommandation : B.** Un papier solide en mars vaut mieux qu'un papier mince en
janvier : le risque n'est pas le rejet, c'est de consommer la crédibilité du sujet
sur une version faible. Si tu tiens à janvier, il faut réduire le périmètre (voir D6)
et accepter zéro validation humaine.

Rappel administratif vérifié : depuis octobre 2026, **tous** les auteurs doivent
avoir un compte OpenReview **et un ORCID** avant la soumission. À faire tôt.

---

## D3 — Modèles hébergés gratuits : autorisés ou non ?

| Option | Avantage | Coût scientifique |
|---|---|---|
| A. Local uniquement | reproductible, logits accessibles, zéro dépendance | plafond à 4 B de paramètres |
| **B. Local + API gratuite en secondaire** | permet de dire « le phénomène tient aussi sur un modèle plus gros » | pas de logits → seulement de la confiance verbalisée ; version qui peut changer ; conditions d'utilisation à lire |
| C. API gratuite comme source principale | modèles plus gros | **rédhibitoire** : non reproductible, et un relecteur le verra |

**Recommandation : B**, avec deux conditions : (i) l'API ne sert qu'à une section
« robustness check » clairement étiquetée avec la version et la date ; (ii) chaque
appel est journalisé. Les résultats principaux restent locaux et non quantifiés.

---

## D4 — Accès à un cluster de calcul ?

C'est la question qui change le plus l'échelle du projet.

| Situation | Conséquence |
|---|---|
| Pas d'accès GPU | modèles ≤ 4 B, cinq langues, conclusions limitées aux petits modèles ouverts |
| **Cluster universitaire (LaBRI / mésocentre)** | modèles 7–8 B en bf16 sur A100, donc une revendication crédible sur « les LLM multilingues » |
| Kaggle (T4 ×2) | 7 B bf16 possible en shardant, mais sessions interrompues et quota hebdomadaire |

**À me dire** : as-tu un accès (même limité, même par candidature) à un cluster via
l'université ? Si oui, l'architecture ne change pas, mais le protocole expérimental
et la portée du papier changent du tout au tout.

---

## D5 — Validation humaine de la condition B

C'est la faiblesse numéro un du design : supprimer les phrases qui contiennent
lexicalement la réponse ne garantit pas que la question devienne sans réponse.

| Option | Effort | Effet |
|---|---|---|
| A. Aucune validation | 0 | il faut écrire « evidence-deleted » et non « unanswerable » ; la contribution reste faible |
| **B. 200 items, toi seul** | ~7 h | accord intra-annotateur, crédibilité minimale |
| C. 200 items, 2 annotateurs indépendants | ~14 h + coordination | accord inter-annotateur (kappa), ce qu'un relecteur attend |

**Recommandation : C si tu peux recruter un collègue ou un étudiant, sinon B.**
L'interface (`data/annotation_interface.html`), le protocole et l'échantillon
stratifié existent déjà.

---

## D6 — Périmètre scientifique

Pour tenir dans le temps disponible, il faut choisir ce qu'on ne fait pas.

| Élément | Garder ? | Raison |
|---|---|---|
| 5 langues × 3 conditions | **oui** | c'est le design, et il est déjà construit |
| 4 modèles | **3 suffisent** (1,5 B, 4 B, + 1 famille différente) | deux tailles d'une même famille + une autre famille ; le quatrième n'apporte pas d'information nouvelle |
| Ablations E6 (bins, sous-ensembles de langues, longueur) | **oui, mais réduites** | ce sont les critiques les plus prévisibles |
| TyDi QA | non | ne couvre que deux des cinq langues |
| Confiance verbalisée | oui, sur un sous-ensemble | c'est la seule mesure comparable à une API |
| Étude de sensibilité à la quantification | **à ajouter** si un jour on utilise des modèles quantifiés | sinon la critique « vos probabilités sont déformées » est imparable |

---

## D7 — Niveau d'autonomie de l'agent

| Option | Description |
|---|---|
| A. Tout valider | tu approuves chaque commande : sûr, épuisant |
| **B. Autonomie encadrée** | l'agent agit seul sur le code, les tests, les figures ; il demande pour toute installation, tout téléchargement > 5 Go, tout run > 1 h, toute décision scientifique |
| C. Autonomie large | l'agent enchaîne tout ; c'est ce qui a produit le manuscrit qui affirmait des résultats inexistants |

**Recommandation : B.** C'est aussi ce que demande ton prompt maître (routine
déléguée, décisions scientifiques soumises).

---

## Format de réponse attendu

```
D1: A
D2: B
D3: B
D4: pas de cluster / oui, accès X
D5: B
D6: ok
D7: B
```

Dès que j'ai ces réponses, je lance P0–P4 (installation), en te montrant la sortie
de chaque porte de contrôle.
