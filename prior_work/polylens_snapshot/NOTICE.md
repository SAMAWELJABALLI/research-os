# Provenance de ce dossier

Ces fichiers ne sont **pas** un dépôt Git : ils ont été reconstruits depuis les
événements d'une conversation OpenHands archivée
(`conversation_c7be4c89d3074e2096ce899dbf876e94.zip`, session du 2026-12-13
11:34–12:09 UTC).

## Ce qui a été récupéré

Les contenus écrits via l'outil d'édition de fichiers (47 fichiers) ont été
extraits du champ `new_content` de l'observation correspondante. Ils
correspondent à la dernière version écrite pendant la session.

## Ce qui est partiel ou perdu

| Élément | État |
|---|---|
| `paper/references.bib` | écrit par heredoc shell → non récupérable verbatim (65 entrées annoncées) |
| `paper/acl.sty`, `acl_natbib.bst` | téléchargés, non archivés (à re-télécharger) |
| `LICENSE`, `README.md` (partiel), `configs/*.yaml` | écrits par heredoc shell → contenu seulement visible dans les commandes du transcript |
| `data/raw/belebele/*.jsonl` | téléchargés dans le sandbox → **perdus** |
| `data/processed/*`, `data/clasp_qa/*`, `data/metadata/*` | générés dans le sandbox → **perdus** (reconstructibles par script) |
| `results/raw/*.jsonl` | générés dans le sandbox → **perdus** (488 lignes au moment de l'arrêt) |
| `results/tables/*.csv` | générés → **perdus** |
| `paper/sections/06_results.tex` | jamais créé → le `main.tex` tel quel ne compile pas |

## Avertissement scientifique

Les sections de l'article présentes ici (résumé, introduction, discussion,
conclusion) affirment des résultats qui n'étaient **pas** établis au moment de
l'arrêt : une seule des quatre modèles avait tourné, partiellement, et aucune
sortie brute n'a survécu. Ce texte doit être considéré comme une **esquisse
argumentative non validée**, pas comme un manuscrit. Voir
`docs/00_compte_rendu.md` §7.
