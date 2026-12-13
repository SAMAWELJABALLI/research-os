# Données

## 1. Source : Belebele

Ce projet dérive son benchmark de **Belebele**, distribué sous **CC BY-SA 4.0**.

| | |
|---|---|
| Titre | The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants |
| Auteurs | Bandarkar, Liang, Muller, Artetxe, Shukla, Husa, Goyal, Krishnan, Zettlemoyer, Khabsa |
| Publication | ACL 2024 (Volume 1: Long Papers), Bangkok |
| Dépôt | <https://github.com/facebookresearch/belebele> |
| Distribution utilisée | `facebook/belebele` sur Hugging Face |
| Révision épinglée | `c8e56b6fb6e58e7000e648ffb8828375ac7c059b` (2026-11-30) |
| Licence | **CC BY-SA 4.0** — <https://creativecommons.org/licenses/by-sa/4.0/> |
| Vérification | licence lue depuis `cardData.license` de l'API Hugging Face ; les 5 fichiers de `data/raw/belebele/` sont identiques octet pour octet à cette révision (comparaison sha256, 2026-12-13) |

Les cinq variantes linguistiques utilisées : `eng_Latn`, `fra_Latn`, `arb_Arab`,
`spa_Latn`, `hin_Deva`. Elles ne sont pas choisies au hasard : elles couvrent trois
familles et trois écritures (latin, arabe, devanagari), et le jeu Belebele garantit
que les 900 items sont strictement parallèles entre elles.

## 2. Dérivé : LINGUAFIDE-QA

**LINGUAFIDE-QA est une œuvre dérivée de Belebele et est donc distribuée sous
CC BY-SA 4.0**, conformément à la clause de partage à l'identique.

© 2026 Samawel Jaballi, Université de Bordeaux, LaBRI (CNRS UMR 5800). Voir
`CITATION.cff` à la racine du dépôt.

Cette mention nominative vit dans le dépôt et dans la fiche du jeu. Elle est retirée
de la version soumise : la revue ARR est en double aveugle, et `scripts/anonymize.sh`
produit l'archive anonymisée à partir de ce fichier.

### Modifications apportées à l'œuvre d'origine

La licence CC BY-SA 4.0 impose d'indiquer les modifications. Voici la liste complète.

1. **Sous-ensemble linguistique.** 5 variantes sur 122.
2. **Échantillonnage.** 400 passages tirés parmi les 900, graine `20270104`, un item
   par passage FLORES (voir `metadata/belebele_alignment_report.json`).
3. **Filtrage.** 171 items conservés après vérification que la réponse dorée est
   localisable dans le passage dans les cinq langues.
4. **Condition B — suppression.** Les phrases du passage qui portent la réponse
   dorée sont supprimées dans les cinq langues (8 paires sans suppression effective
   sont signalées dans `metadata/linguafide_qa_validation.json`).
5. **Condition C — substitution neutre.** Ces mêmes phrases sont remplacées par des
   phrases d'un autre passage de la même langue, de longueur comparable, qui ne
   contiennent pas la réponse.
6. **Format.** Conversion en JSONL, une ligne par (item, langue, condition).
7. **Ajout d'une cinquième option d'abstention** au prompt d'évaluation. Cette
   option n'est pas stockée dans le champ `options` ; elle est ajoutée par le
   constructeur de prompt (`src/inference/prompts.py`).

Aucune réponse, aucun passage et aucune traduction n'a été modifié par nos soins.
Le texte des passages est celui de Belebele, à l'exception des phrases supprimées ou
substituées en conditions B et C.

## 3. Fichiers

```
raw/belebele/<lang>.jsonl          copie non modifiée de la source, 5 fichiers
processed/belebele_parallel.jsonl  alignement des 5 variantes, 900 clés
linguafide_qa/linguafide_qa.jsonl  le benchmark, 2 565 enregistrements
linguafide_qa/linguafide_qa_stats.json
pilot/pilot.jsonl                  pilote hors benchmark, 23 items, 345 enregistrements
selection_bias/selection_audit.jsonl  les 400 items étiquetés retenu / écarté (E7)
pilot/pilot_stats.json
processed/belebele_pilot.jsonl     les 88 passages que l'échantillon n'utilise pas
metadata/belebele_alignment_report.json
metadata/linguafide_qa_validation.json
metadata/checksums.sha256          11 empreintes
annotation_sample.jsonl            200 paires A/B pour la validation humaine
annotation_interface.html          interface hors ligne
annotation_protocol.md             protocole d'annotation
DATASET_CARD.md                    fiche du jeu dérivé
```

Le pilote est construit depuis les 88 passages FLORES que l'échantillon principal
n'utilise pas, avec la même construction et les mêmes filtres. Il ne partage aucun
passage avec le benchmark (`test_pilot_disjoint_from_benchmark`).

Vérification des empreintes :

```bash
cd data && sha256sum -c metadata/checksums.sha256
```

## 4. Comment citer

Pour le jeu source, la référence est celle de Belebele (clé
`bandarkar-etal-2024-belebele` dans `paper/_anthology_entries.bib`) :

> Lucas Bandarkar, Davis Liang, Benjamin Muller, Mikel Artetxe, Satya Narayan
> Shukla, Donald Husa, Naman Goyal, Abhinandan Krishnan, Luke Zettlemoyer, and
> Madian Khabsa. 2024. The Belebele Benchmark: a Parallel Reading Comprehension
> Dataset in 122 Language Variants. In *Proceedings of the 62nd Annual Meeting of
> the Association for Computational Linguistics (Volume 1: Long Papers)*, pages
> 749–775, Bangkok, Thailand. Association for Computational Linguistics.
> <https://aclanthology.org/2024.acl-long.44/> — doi 10.18653/v1/2024.acl-long.44

Toute redistribution de LINGUAFIDE-QA doit conserver cette attribution, indiquer
les modifications listées en §2, et rester sous CC BY-SA 4.0.
