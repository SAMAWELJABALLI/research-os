# PROJECT_STATUS

Dernière mise à jour : 2026-12-30 (après le pilote).

## Phase

**Pilote exécuté et vérifié pour trois modèles. EuroLLM répond au niveau du hasard : Llama 3.2 1B
est essayé à sa place, pilote à faire. Aucun test d'hypothèse n'a été lancé.**

## État vérifié

| Élément | État | Preuve |
|---|---|---|
| Benchmark | 171 items, 2 565 enregistrements, reconstruits à l'identique sur le Mac | `data/metadata/checksums.sha256` |
| Pilote (23 items hors benchmark) | 3 × 115 lignes, fp32, MLX ; valide pour les deux Qwen, plancher pour EuroLLM | `results/raw/pilot__*.jsonl`, `DECISIONS.md` |
| `main`, 171 items | 0,5B et 1,5B faits (2026-12-13, avant le pilote : déviation au §12) | `results/raw/main__*.jsonl` |
| `evidence` A/B/C | 0,5B fait, 1,5B manquant | `results/raw/evidence__*.jsonl` |
| E7, 229 items écartés | non exécuté | — |
| Confiance verbalisée, option complète (50 items) | non exécutés (seul le test de format l'est) | — |
| Validation humaine de la condition B | **non commencée** | `data/annotation_sample.jsonl` |
| Tests H1 à H4 | code écrit, testé sur données synthétiques, jamais lancé sur les vraies | `experiments/hypothesis_tests.py` |

## Prochaines actions

1. Porteur de projet : accord pour l'inférence Qwen manquante (`scripts/run_main_mac.sh qwen`).
2. Porteur de projet : accès à Llama 3.2 1B, puis pilote (`scripts/run_pilot.sh`). Conditions d'admission au §12.
3. Validation humaine de la condition B, avant toute analyse de E4.

L'état antérieur (2026-12-13) est dans l'historique git.
