# Provenance des fichiers repris de l'archive

Le 2026-12-13, les fichiers du projet ont été récupérés depuis
`conversation_c7be4c89d3074e2096ce899dbf876e94.zip`, une conversation OpenHands
du même jour (830 événements, un seul message utilisateur, 35 minutes de travail).

## Comment

Les contenus ont été extraits des événements `FileEditorObservation.new_content`
et des blocs de commandes, puis écrits sur disque. Aucun fichier n'a été inventé.

## Limite importante

Les corrections que l'agent avait appliquées **par shell** (`sed`, `python -c`) ne
sont pas journalisées dans les événements. Le code récupéré est donc l'état d'avant
ces corrections. Elles ont été reconstruites et vérifiées par reproduction des
résultats — voir `DECISIONS.md` § « Reconstruction du code ».

Les fichiers ont ensuite été promus à la racine du dépôt ; l'état brut de la
récupération reste accessible dans le commit `851f7f9`.

## Ce qui n'a pas pu être récupéré

- **Toutes les sorties de modèle** (`results/raw/*.jsonl`). Le sandbox d'origine était
  éphémère. Un seul modèle sur quatre avait tourné, et partiellement (488 lignes sur
  1 250).
- Les figures et les tables dérivées de ces sorties.
- L'état exact du dernier patch de `experiments/E3_abstention/run.py`.

## Conséquence

Aucun chiffre de résultat de la session d'origine n'est réutilisable. Les chiffres
relatifs à la **construction des données** ont été revérifiés par exécution dans ce
dépôt (voir `PROJECT_STATUS.md`).
