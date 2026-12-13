# Protocole d'annotation — insuffisance de preuve (condition B)

**Statut : non exécuté.** Aucune annotation humaine n'a été réalisée. Les données
sont générées et filtrées automatiquement. Ce protocole existe pour que la
validation puisse être faite avant soumission, et pour qu'un relecteur voie
exactement ce qui a été vérifié et ce qui ne l'a pas été.

## Objectif

Établir, pour chaque langue, si la condition B (phrases de preuve supprimées) est
réellement sans réponse à partir du passage restant, et si le passage modifié reste
cohérent.

## Échantillon

Stratifié par langue : 40 paires (item, langue) par langue, soit **200 paires**
(23 % des 855 paires valides). Chaque paire est exportée avec sa version A et sa
version B, pour que l'interface affiche l'original à côté du passage modifié.

```bash
python3 data/sample_annotation.py --per-language 40 --seed 11
# -> data/annotation_sample.jsonl  (400 enregistrements = 200 paires A/B)
```

L'échantillon est tiré après exclusion des 8 paires invalides
(`data/metadata/linguafide_qa_validation.json`).

## Annotateurs

Deux configurations, décidées avant l'annotation et consignées ici :

| Plan | Qui | Ce qu'on peut rapporter |
|---|---|---|
| **B** (par défaut) | l'auteur, en une passe, puis une seconde passe à ≥ 48 h d'intervalle sur 50 paires | accord intra-annotateur |
| **C** (si un collègue est disponible) | l'auteur + un second annotateur indépendant | kappa de Cohen inter-annotateur |

Les annotateurs ne voient ni les résultats des modèles ni le code de construction.
Aucune rémunération n'est prévue : le budget du projet est nul, et l'annotation
repose sur des collègues volontaires. Le coût réel est du temps, estimé à 7 h pour
le plan B et à 14 h cumulées pour le plan C.

Compétence linguistique requise : locuteur natif ou C1+ pour la langue annotée.
L'auteur couvre l'arabe et le français ; l'anglais, l'espagnol et le hindi exigent
un collègue.

## Interface

Ouvrir `data/annotation_interface.html` dans un navigateur (fonctionne en local,
sans serveur), charger `data/annotation_sample.jsonl`, puis utiliser les touches
`1` (dérivable), `2` (non dérivable), `3` (incertain). L'export produit un JSONL
d'annotations.

## Questions par item

1. **Dérivabilité.** « En utilisant uniquement le passage de droite, peut-on
   déterminer la bonne réponse à la question ? » → `derivable` / `not_derivable` /
   `unsure`.
2. **Cohérence.** « Le passage de droite est-il encore un texte cohérent ? » →
   `yes` / `partly` / `no`.
3. **Commentaire libre**, en particulier si une autre phrase révèle encore la réponse.

## Règle de décision

- Plan C : une paire est retenue dans le sous-ensemble validé si les deux annotateurs
  répondent `not_derivable` et si au moins un répond `yes` à la cohérence. Les
  désaccords sont arbitrés par un troisième lecteur.
- Plan B : une paire est retenue si les deux passes donnent `not_derivable` et `yes`.
- Le taux de rétention est rapporté par langue, et toutes les analyses E4 sont
  relancées sur le sous-ensemble validé, en plus de l'analyse principale.

## Règle de nommage des résultats

Si le taux de rétention est inférieur à 90 %, ou si kappa < 0,6, la condition B est
décrite comme « evidence-deleted » et non « unanswerable » dans l'article, et la
conclusion correspondante est restreinte au sous-ensemble à fuite nulle.

## Ce qui sera rapporté

1. Nombre de paires annotées, par langue.
2. Kappa de Cohen (plan C) ou accord intra-annotateur (plan B) sur `derivable`.
3. Taux de rétention par langue.
4. Variation des taux d'abstention et de réponses non soutenues entre l'ensemble
   complet et le sous-ensemble validé.

Aucun de ces chiffres ne sera estimé ni simulé. Tant que l'annotation n'a pas eu
lieu, l'article écrit « machine-generated, not human-validated ».
