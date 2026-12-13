# PROJECT_STATUS

Dernière mise à jour : 2026-12-13 (session 3, audit machine reçu, P1 ouvert).

## Phase

**Données reconstruites et vérifiées. Manuscrit purgé de ses résultats non obtenus.
Aucune expérience exécutée. Aucun modèle installé.**

Audit du Mac reçu (M3, 16 Go, 187 Go libres, brew/git/uv/node présents, LaTeX et
Ollama absents). P1 fermé côté dépôt : dépendances déclarées et verrouillées,
backend MLX bf16 écrit, parité des moteurs testée. Reste à exécuter P2–P4 sur la
machine : Ollama, agent, MLX, LaTeX, données, pilote.

## Ce qui est vrai aujourd'hui, et vérifiable

| Élément | État | Preuve |
|---|---|---|
| Données brutes Belebele, 5 langues | présentes, empreintes figées | `data/metadata/checksums.sha256` |
| Alignement 5 langues | 900 clés identiques, position dorée identique à 100 % | `data/metadata/belebele_alignment_report.json` |
| Benchmark dérivé | 400 → 296 → **171 items**, **2 565 enregistrements** | `data/linguafide_qa/linguafide_qa_stats.json` |
| Validation de la construction | 0 erreur de reconstruction, 8 paires invalides, 99,88 % sous 0,5 de fuite | `data/metadata/linguafide_qa_validation.json` |
| Échantillon d'annotation | 200 paires (40 par langue), versions A et B | `data/annotation_sample.jsonl` |
| Tests | **16 passent, 1 sauté** (parité des moteurs, faute de torch ici) | `uv run pytest tests -q` |
| Environnement | Python 3.12 verrouillé, 83 paquets | `pyproject.toml`, `uv.lock` |
| Moteurs | MLX (≤ 4B, palier A), transformers (8B, palier B), aucun résultat quantifié | `PREREGISTRATION.md` §6.5 |
| Précision | **fp32 décidé** : fp16 refusé (Brier 0,013-0,015 ; 3-5 % de bascules), bf16 inutilisable (12-14 %). Palier B suspendu (40 Go requis) | `PREREGISTRATION.md` §6.5, §12.2 |
| Manuscrit | compile-squelette ; résultats, discussion, conclusion **vidés** | `paper/sections/` |
| Bibliographie | 43 entrées ACL extraites de l'anthologie + 7 hors ACL vérifiées | `paper/references.bib` |
| Licence des données | CC BY-SA 4.0, attribution et modifications | `data/README.md` |
| Pré-enregistrement | gelé, seuils figés, puissance détaillée, pilote exclu, moteur et non-quantification §6.5 | `PREREGISTRATION.sha256` |
| Pilote | 23 items hors benchmark, option A : pipeline, coût, contrôle de π̂ | `data/pilot/` |
| Biais de sélection | analyse prévue (E7), 171 vs 229, étiquettes prêtes | `data/selection_bias/` |
| Identité | Samawel Jaballi, Université de Bordeaux, LaBRI | `CITATION.cff` |
| Licence | code MIT, données CC BY-SA 4.0 | `LICENSE`, `data/README.md` |
| Soumission anonyme | script prêt et testé | `scripts/anonymize.sh` |

Les chiffres ci-dessus ont été obtenus **par exécution** dans cette session, pas
recopiés de la session précédente. Ils reproduisent exactement ceux de l'archive
(171 items, 2 565 enregistrements, 62 % d'accord inter-langues sur la suppression,
8 paires sans suppression).

## Ce qui n'existe pas

- **Aucun résultat de modèle.** `results/raw/` est vide : les sorties de la session
  précédente ont disparu avec le sandbox.
- **Aucune validation humaine** de la condition B.
- ~~Aucun nom arrêté~~ : **LINGUAFIDE / LINGUAFIDE-QA**, validé le 2026-12-13.
- **Aucune date officielle** pour le cycle ARR visé.
- Pas de `requirements.txt` ni d'environnement gelé : ils seront produits en P1 sur
  la machine cible, pas ici.

## Prochaine action

1. Porteur de projet : `bash scripts/audit_mac.sh` → sortie transmise.
2. Porteur de projet : créer le dépôt privé, puis pousser.
3. P1 à P4 avec portes de contrôle, une porte à la fois, sortie montrée avant de
   passer à la suivante.
