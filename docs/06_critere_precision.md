# Critère de précision, écrit avant le run

> **Document de travail, remplacé.** Le critère qui fait foi est
> `PREREGISTRATION.md` §12.1, amendement daté du 2026-12-13. Ce qui suit garde la
> trace du raisonnement : la section « Le critère » a été remplacée (l'ECE n'est
> plus un critère de décision, elle devient descriptive), et la section « Risque
> identifié » est ce qui a motivé le remplacement. Les sections sur le dispositif,
> les métriques et le contrôle par modèle candidat restent valables.

Date : 2026-12-13. Écrit **avant** l'exécution de E9 étendu, et commité pour que
l'antériorité soit vérifiable dans l'historique Git.

Ce document fixe ce qui compte comme succès de fp16. Il ne modifie pas
`PREREGISTRATION.md` §6.5 : l'amendement, s'il y a lieu, viendra après, sur ces
chiffres et avec l'accord du porteur de projet.

## La question

bf16 s'écarte de fp32 de 6,2 points de probabilité sur les items incertains.
fp16 s'écarte de 0,9 point. Mais l'écart par item n'est pas ce qu'on publie : ce
qu'on publie, ce sont des ECE et des CLCD, par langue et entre langues. C'est donc
l'effet sur ces métriques qui décide.

## Le dispositif

| Paramètre | Valeur |
|---|---|
| Items | 100 par langue, tirés à graine fixe parmi les 171 retenus (§12.1.1) |
| Langues | les 5 (eng, fra, arb, spa, hin) |
| Modèles | Qwen2.5-0.5B-Instruct et Qwen2.5-1.5B-Instruct |
| Modes | fp32 (référence), fp16, bf16 |
| Moteurs | transformers sur MPS, MLX |
| Tâche | scoring 4 options, condition A |

250 prompts par cellule, 12 cellules par modèle.

## Les métriques

**ECE par langue** : `src.metrics.calibration.ece`, 15 tranches d'égale largeur sur
la confiance de l'option choisie. C'est la définition déjà utilisée par E1.

**CLCD par langue** : contribution d'une langue à la dispersion, c'est-à-dire la
moyenne sur les items de |c_il − moyenne_k c_ik|. Se décompose exactement en les
termes de paire de `src.metrics.consistency.clcd_item`.

**Terme de paire (a, b)** : moyenne sur les items de |c_ia − c_ib|. C'est le terme
qui entre dans CLCD et c'est lui qui porte les hypothèses interlangues.

**Écart de paire** : pour une paire (a, b), `écart = métrique_a − métrique_b`.
C'est cette quantité, et non le niveau absolu, que testent H1–H5.

## Le critère

fp16 est adopté si, **pour toutes les paires de langues et pour les deux modèles** :

```
|écart_fp16(paire) − écart_fp32(paire)| < 0,01   pour l'ECE
|écart_fp16(paire) − écart_fp32(paire)| < 0,01   pour le CLCD
```

Un point de pourcentage. Justification : les effets visés par H1–H5 sont de l'ordre
de quelques points ; une précision qui déplace un écart interlangue d'un point est
du même ordre que ce qu'on prétend mesurer, et ne peut pas être adoptée pour un
résultat principal.

**Sinon** : fp32, et plafond de taille à ~2B (16 Go ne contiennent pas 4B en fp32).

## Résolution de la mesure, notée avant le run

Avec 50 items et 15 tranches, chaque tranche contient environ trois items. Un seul
changement d'argmax déplace l'ECE d'environ 0,02 : le seuil de 0,01 est donc plus
fin que la granularité de la mesure. Un échec peut venir d'un item isolé autant que
d'un biais de précision.

Pour que le verdict soit interprétable, le rapport donne aussi le nombre d'items
dont l'argmax change entre fp16 et fp32, par langue. Si un refus s'accompagne de
moins de 3 % de réponses changées, l'écart de métrique vient de la granularité et
non d'un déplacement systématique : on le signale dans le rapport au lieu de le
présenter comme un effet de précision.

**Le seuil de 0,01 ne bouge pas pour autant.** Cette note change l'interprétation
d'un échec, pas la règle d'adoption.

## Contrôle préalable par modèle candidat

Avant d'inclure un modèle dans l'étude, contrôle fp16 contre fp32 sur 20 items :

- aucune valeur NaN ou infinie dans les probabilités ou les logits ;
- masse des lettres dans [0,9 ; 1,0] dans les deux modes ;
- écarts d'ECE et de CLCD par langue sous 0,01.

Un échec sur un point suffit à refuser le modèle en fp16, et à le basculer en fp32
s'il tient, ou à l'écarter. Gemma est explicitement en observation : les
activations de certaines variantes dépassent la plage fp16.

## Ce qui n'est pas décidé ici

- Aucune modification de §6.5 avant les chiffres.
- Aucun run principal avant l'amendement.
- Le seuil de 0,01 ne sera pas déplacé après avoir vu les résultats.

## Risque identifié avant le run : la résolution de l'ECE

Ajouté le 2026-12-13, avant toute exécution, et sans changer la règle ci-dessus.

Une simulation sur 400 tirages, avec des confiances réalistes et une perturbation
gaussienne de 5e-3 — l'ordre de grandeur de l'effet fp16 mesuré sur les
probabilités — donne, pour l'écart d'ECE :

| n | variante | médiane | p90 | max |
|---|---|---|---|---|
| 50 | 15 tranches égales | 0,0080 | 0,0267 | 0,0773 |
| 50 | 15 tranches de masse égale | 0,0035 | 0,0364 | 0,0630 |
| 50 | 10 tranches égales | 0,0054 | 0,0254 | 0,0566 |
| 150 | 15 tranches égales | 0,0068 | 0,0180 | 0,0336 |

Avec une perturbation de 1e-6 — des probabilités numériquement identiques — l'écart
reste à 0,0000 sur 400 tirages. L'instabilité vient donc du déplacement d'items
entre tranches, pas d'un défaut de l'implémentation, et aucune variante de
découpage ne la corrige.

Conséquence : sur 10 paires de langues, le maximum de |écart_fp16 − écart_fp32|
dépassera 0,01 même pour une précision parfaitement acceptable. **Le critère tel
qu'il est écrit rejettera très probablement fp16, et le motif sera la granularité
de l'ECE, pas la précision.**

Le même calcul sur le Brier top-label, qui est continu, donne un p90 de 0,00105 à
n=50 pour la même perturbation : un ordre de grandeur sous le seuil envisagé.

Trois sorties possibles, à trancher par le porteur de projet avant le run :

1. Garder l'ECE comme critère et porter n à 400 par langue (p90 = 0,011, encore
   marginal, et 8 fois plus de calcul).
2. Garder l'ECE en descriptif avec intervalles de confiance bootstrap, et porter le
   critère d'adoption sur le Brier top-label (seuil à fixer, par exemple 0,002).
3. Garder le critère tel quel et accepter que fp16 soit rejeté : on passe en fp32
   avec plafond à ~2B.

Aucune de ces options n'est appliquée. Le critère reste celui du haut de ce
document jusqu'à décision explicite.
