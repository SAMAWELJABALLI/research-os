# Palier B : 7,6B en fp32 sur A100 80 Go

Le §6.5 exige fp32 pour tout résultat principal. Ce document chiffre ce que coûte
ce choix au palier B, et fournit les éléments d'une demande d'accès Jean Zay.

## Pourquoi 80 Go et pas 40

| Modèle | Poids fp32 | + activations et cache | Carte minimale |
|---|---|---|---|
| 1,5B | 6 Go | ~8 Go | 16 Go (local) |
| 3B | 12 Go | ~15 Go | 24 Go |
| 7,6B | 30 Go | ~35 Go | 40 Go, à condition de ne pas dépasser un lot de 4 |
| 7,6B, lot de 8, 2 048 jetons | 30 Go | ~38 Go | **80 Go** |

Le 40 Go est théoriquement suffisant avec un lot de 1. En pratique, un lot de 8
avec des prompts de 250 à 600 jetons laisse peu de marge, et une seule allocation
ratée au mauvais moment fait échouer le run entier. La partition 80 Go coûte le
même prix au projet et supprime ce risque.

## Coût en heures GPU

Pas de génération : on ne lit que les logits de la position finale. Le coût est
donc un préremplissage, `2 × paramètres × jetons`.

| | valeur |
|---|---|
| Prompts par passe | 171 items × 5 langues = 855 |
| Jetons par prompt | ~250 (mesuré sur Belebele) |
| FLOPs par passe | 2 × 7,6e9 × 214 000 ≈ 3,3 PFLOP |
| Débit fp32 réaliste sur A100 (TF32 désactivé) | 8 à 10 TFLOPS |
| **Temps de calcul par passe** | **5 à 7 min** |
| Chargement du modèle et tokenisation | ~3 min |
| **Par passe, tout compris** | **~10 min = 0,17 h GPU** |

Programme complet :

| Tâche | Passes | Heures GPU |
|---|---|---|
| Principale, 7,6B, 5 langues | 1 | 0,17 |
| Conditions B et verbalisée | 2 | 0,35 |
| Ablations de langue (4 sous-ensembles) | 4 | 0,70 |
| 3B en fp32, mêmes conditions | 3 | 0,20 |
| Reprises et erreurs (facteur 3) | — | 1,50 |
| **Total** | | **≈ 3 h** |

Demande recommandée : **100 heures GPU**, soit un facteur 30 sur le besoin
calculé. Ce n'est pas de la marge de confort : un run de calibration qui échoue à
mi-parcours doit être refait en entier, et les ablations de langue ne sont pas
encore toutes arbitrées. Une demande de 100 h est vérifiable par un relecteur à
partir du tableau ci-dessus.

## Paragraphe de justification (à joindre à la demande)

> Ce projet mesure la calibration et la prédiction sélective de modèles de langue
> multilingues sur Belebele (5 langues, 171 items). La calibration est la quantité
> étudiée : elle est déplacée par la précision numérique des poids. Une étude
> préalable sur 0,5B, 100 items et 5 langues a mesuré ce déplacement — 3 à 5 % des
> réponses changent en fp16, 12 à 14 % en bf16, et fp16 échoue au critère
> pré-enregistré sur les deux moteurs d'inférence testés. Les résultats principaux
> sont donc produits en fp32, sans TF32, ce qui interdit la quantification et porte
> le modèle de 7,6B à 30 Go de poids.
>
> Le besoin de calcul est faible et entièrement de l'inférence : aucune phase
> d'entraînement, aucun ajustement. Une passe complète sur 855 prompts représente
> 3,3 PFLOP, soit environ dix minutes sur une A100 80 Go en fp32 strict. Le
> programme complet — modèle principal, conditions B, ablations de langue, modèle
> 3B et reprises — représente environ 3 heures GPU. Nous demandons 100 heures GPU
> pour couvrir les reprises et les ablations non encore arbitrées.
>
> L'accès à une carte de 80 Go plutôt que 40 Go n'est pas un confort : avec 30 Go
> de poids en fp32, un lot de 8 et des prompts de 600 jetons, la marge sur 40 Go
> est insuffisante et une allocation ratée fait échouer le run entier. Le code est
> déterministe, versionné, et chaque run écrit une entrée de journal avec machine,
> device, précision et versions, ce qui rend les résultats reproductibles.

## Ce qu'il reste à vérifier avant soumission

- Le nom exact de la partition 80 Go et la contrainte associée sur la
  documentation IDRIS courante : `gpu_p5` et `a100_80gb` sont écrits ici d'après
  l'état connu, à confirmer.
- Le nom de l'allocation (`--account=...@a100`) attribuée au projet.
- L'accès au modèle : Qwen2.5-7B-Instruct est en Apache 2.0, sans demande
  préalable ; un Llama-3.1-8B demanderait une licence à accepter sur le nœud, donc
  un jeton HF et une connexion sortante.
