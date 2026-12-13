# research-os — environnement de recherche NLP assisté par agents

État : **phase d'analyse terminée, aucune installation effectuée.** En attente de
validation (`docs/04_decisions_a_prendre.md`).

## Par où commencer

1. `docs/00_compte_rendu.md` — ce que contient l'archive, ce qui a été fait, où ça
   s'est arrêté, ce qui est vérifié, ce qui ne l'est pas, et les sept problèmes
   détectés.
2. `docs/01_audit_solutions_gratuites.md` — ce qui est réellement gratuit au
   2026-12-13, avec les limites, et le budget mémoire sur 16 Go.
3. `docs/02_architecture.md` — l'architecture proposée (quatre plans) et les
   mécanismes anti-fabrication.
4. `docs/03_plan_installation.md` — les phases P0–P8, commandes exactes, portes de
   contrôle, retours arrière.
5. `docs/04_decisions_a_prendre.md` — les six décisions qui bloquent la suite.

## Contenu du dépôt

```
docs/                     analyse, audit, architecture, plan, décisions
scripts/audit_mac.sh      audit lecture seule de ta machine (à lancer en premier)
prior_work/polylens_snapshot/
                          fichiers récupérés de la session précédente
                          (code, données préparées non incluses, manuscrit non validé)
archive_events/           830 événements JSON de la conversation archivée
conversation_*.zip        archive d'origine
```

## Ce qui a été vérifié aujourd'hui

ACL 2027 / ARR (dates, format), huit articles de l'ACL Anthology, licences et
révisions des quatre modèles, licence de Belebele, retrait de GitHub Models,
maintenance du CLI OpenHands, MLX dans Ollama, modèle économique d'OpenAlex.
Détail et sources dans `docs/00_compte_rendu.md` §6.

## Ce qui n'a pas été fait, volontairement

Aucune installation, aucun téléchargement, aucune modification du système. Le plan
attend ta validation.
