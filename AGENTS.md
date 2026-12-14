# AGENTS.md

## Chemins et périmètre

Le dépôt vit dans `~/research/research-os` sur le Mac de l'auteur. C'est le seul
répertoire de travail : aucune commande hors de ce dossier sans accord explicite.

## Moteur d'inférence (pré-enregistrement §6.5)

- Palier A, local, modèles ≤ 4B : `--backend mlx`, **bf16**, un prompt à la fois.
- Palier B, GPU, modèles 8B : `--backend transformers`, bf16.
- **Aucun résultat principal quantifié.** Le 4 bits n'existe que comme étude de
  sensibilité secondaire, sur un seul 4B, et jamais dans un test d'hypothèse.
- Avant tout run : `uv run pytest tests/test_backend_parity.py -q`. Les deux moteurs
  doivent s'accorder à 1e-2 près sur les probabilités, argmax identique.
- Mémoire de pointe lue dans le moteur, budget 12 Go sur 16. Marge négative : on
  change de modèle, pas de budget.
- Précision : **fp32 pour tous les runs principaux** (§6.5, amendé le 2026-12-13).
  fp16 a été refusé par le critère du §12.1 (Brier 0,013-0,015 contre 0,002 ; 3-5 %
  de réponses changées), bf16 est inutilisable (12-14 %). Le palier B est suspendu :
  8B en fp32 demande 40 Go de VRAM, aucune offre gratuite n'en donne. Outils :
  `experiments/E9_parity/run.py` (mesure), `margins.py` (marge top1−top2 des items
  qui changent), `appendix.py` (tables LaTeX). L'ECE ne décide rien.
- Piège documenté : le Brier top-label contient l'indicatrice de bonne réponse, donc
  il est **discontinu** comme le taux de basculement. Un critère sur le Brier à n=100
  teste la largeur de l'intervalle (0,017), pas un biais. Voir §12.2.
- Embeddings liés : Qwen2.5-0.5B/1.5B n'ont pas d'attribut `lm_head` sous mlx_lm
  (la tête est `embed_tokens.as_linear`). `head_fp32_weight` gère les deux cas ;
  côté transformers, la copie fp32 ne doit jamais partager le stockage du modèle
  (`copy=True`), sinon une écriture corromprait les embeddings.
- `src/inference/run.py` : `--dtype float32` par défaut, `--device auto` (mps si
  disponible). Les runs du palier A passent par `scripts/run_tier_a.sh` (un lot par langue,
  entrée au LEDGER après chaque lot, reprise automatique).
- Le runner s'arrête si les probabilités sont non finies ou si la masse des options
  s'effondre (`check_scores`), et écrit `results/logs/guard__*.json`.

## Nature du dépôt

Espace de travail de conception d'un environnement de recherche NLP assisté par
agents, pour un chercheur en NLP (Université de Bordeaux / LaBRI), sur MacBook Air
M3, 16 Go de mémoire unifiée, budget zéro.

Ce dépôt contient le projet lui-même (`paper/`, `src/`, `experiments/`, `data/`,
`tests/`) et la documentation de conception (`docs/`). Aucun environnement Python
n'est installé ici : les installations se font sur la machine cible, en P1.

État au 2026-12-13 : données reconstruites et vérifiées par exécution, manuscrit
purgé de ses résultats non obtenus, aucune expérience lancée. Voir
`PROJECT_STATUS.md` et `DECISIONS.md`.

## Règles de travail non négociables

1. Ne jamais présenter une expérience comme exécutée si elle ne l'a pas été.
2. Ne jamais écrire un nombre dans un `.tex` à la main : uniquement via
   `paper/generated/` produit par `scripts/make_tables.py`.
3. Ne jamais écrire une entrée bibliographique de mémoire : extraction depuis
   `lit/anthology.bib` ou Crossref, avec URL/DOI.
4. Toute décision scientifique (question, hypothèse, métrique, seuil) est soumise
   à l'utilisateur avant exécution.
5. Toute installation, tout téléchargement > 5 Go, tout run > 1 h : accord préalable.
6. Un résultat non commité et non poussé n'existe pas (le sandbox précédent a été
   détruit avec 488 lignes de résultats).
7. L'identité de l'auteur est déclarée **une seule fois**, dans `CITATION.cff`. Les
   fiches la répètent à l'identique (CC BY-SA l'exige) ; `scripts/anonymize.sh` refuse
   de produire l'archive de soumission si les deux divergent. Ne jamais écrire le nom
   ailleurs : ni dans le manuscrit, ni dans le code, ni dans les résultats.
8. Le nom est arrêté : **LINGUAFIDE** (système) et **LINGUAFIDE-QA** (benchmark),
   validé le 2026-12-13. Ne pas l'écrire sous une autre forme ; les macros `\sys` et
   `\bench` de `paper/main.tex` sont la seule source.
8. Le pré-enregistrement (`PREREGISTRATION.md`) est gelé avant le premier run. Toute
   déviation ultérieure va dans `DECISIONS.md`, jamais en réécrivant le protocole.

## Contexte technique à ne pas réapprendre

- Les logits non quantifiés sont indispensables pour un travail sur la calibration :
  bf16/fp16, donc ≤ 4 B de paramètres sur 16 Go.
- Cache KV Qwen3-4B/8B : ~144 Kio par token → 4,6 Go à 32 k de contexte.
- L'agent et les expériences ne tournent jamais en même temps (16 Go partagés).
- Ollama exige `OLLAMA_CONTEXT_LENGTH >= 22000`, sinon OpenHands se comporte comme
  un chatbot.
- Le CLI OpenHands n'est plus maintenu ; utiliser Agent Canvas.
- `correct_answer_num` de Belebele est en base 1.
- pdflatex ne façonne pas l'arabe ni le devanagari : lualatex + fontspec.

## Fichiers de référence

- `docs/00_compte_rendu.md` — analyse de l'archive, état réel du projet.
- `docs/02_architecture.md` — architecture cible et arborescence.
- `docs/03_plan_installation.md` — phases, commandes, portes de contrôle.
- `prior_work/NOTICE.md` — ce qui a été récupéré de l'archive et ce qui est perdu.
- `DECISIONS.md` — décisions du porteur de projet et corrections de reconstruction.
- `PREREGISTRATION.md` — protocole, deux paliers de calcul.
- `docs/05_verification_nom.md` — vérification du nom, limites de la vérification.
- `data/README.md` — attribution et licence (CC BY-SA 4.0), modifications apportées.
- `CITATION.cff` — identité de l'auteur, unique source.
- `PREREGISTRATION.md` + `PREREGISTRATION.sha256` — protocole gelé ; tout changement
  passe par le §12 et une nouvelle empreinte.

## Commandes de contrôle

```bash
uv sync                                    # environnement verrouillé (Python 3.12)
uv run pytest tests -q                     # 16 tests, parité des moteurs incluse
python3 data/validate_data.py              # rapport de validation
python3 scripts/check_arr_dates.py --after "January 2027"
python3 scripts/power_analysis.py          # différences détectables
python3 scripts/check_manuscript.py        # refs, citations, placeholders
python3 data/prepare_belebele.py --pilot   # 88 passages hors échantillon
python3 data/construct_linguafide_qa.py --source data/processed/belebele_pilot.jsonl --out-dir data/pilot
python3 data/build_selection_audit.py      # étiquettes retenu/écarté pour E7
python3 experiments/E7_selection_bias/run.py
python3 experiments/E4_insufficient_evidence/audit_stimuli.py   # B et C font-ils ce qu'ils annoncent
python3 experiments/E4_insufficient_evidence/run.py             # A, B, C, exclusions par comparaison
python3 scripts/check_step1.py results/raw/evidence__*.jsonl     # plomberie, aucune métrique
python3 experiments/E6_ablation/format_failure.py                # échec de format verbalisé
bash scripts/anonymize.sh                  # archive de soumission anonymisée
python3 scripts/build_bib.py --anthology /tmp/anthology.bib  # 43 entrées ACL
```

## Construction du papier

Le manuscrit se compile en **XeLaTeX**, pas en pdfLaTeX : arabe et devanagari sont dans
le texte, et `fontspec` refuse `fontenc`. Ne jamais réintroduire `times`, `fontenc` ni
`inputenc`.

```bash
cd paper && tectonic -X compile main.tex --keep-logs   # XeTeX par défaut
```

- `paper/acl.sty` et `paper/acl_natbib.bst` viennent de `acl-org/acl-style-files` ;
  ne pas les éditer, les remplacer à la source.
- `paper/fonts/` embarque Amiri et Noto Sans Devanagari : le PDF doit se compiler sur
  une machine où ces polices ne sont pas installées. Les charger par `Path=`, pas par
  nom.
- bidi (tiré par polyglossia pour l'arabe) impose l'ordre des paquets : `graphicx`,
  `xcolor`, `url`, `amsmath`, `amsthm` **avant** `polyglossia`, sinon bidi s'arrête.
- `\artext{}` et `\hitext{}` pour tout exemple en langue ; du texte brut dans un
  `tabular` reste dans Termes et sort en caractères manquants.
- `\gentable{chemin}` (sans `.tex`) : `\IfFileExists`, donc le PDF compile même quand
  un tableau n'est pas encore généré. Les tableaux sortent dans `paper/tables/`
  (`scripts/make_tables.py`), les annexes dans `results/appendix/`.
- `main.pdf`, `.log`, `.blg` et `paper/tables/` sont ignorés par git.

## Cellules sans intervention (E4)

Les conditions B et C ne font pas toujours ce qu'elles annoncent, et le fichier de
validation ne le voit pas toujours : une réponse d'or sans recouvrement lexical rend la
suppression vide, la fuite vaut zéro et le contrôle passe. `src/metrics/stimuli.py`
mesure, sur le texte seul, les cellules où B est identique à A et celles où C l'est ou
laisse plus de 25 % des tokens de la réponse. Chaque comparaison de E4 exclut son
propre ensemble (A contre B : 847 cellules ; A contre C et B contre C : 836) et E4
rapporte `n_AB`, `n_AC`, `n_BC` par langue. Ne jamais remplacer ces comptes par un
`dropna` silencieux.

## Pièges de reproduction

**Génération et padding.** `model.generate` sur un lot exige
`tokenizer.padding_side = "left"`. Avec le padding à droite (le défaut), le modèle
continue la séquence après les jetons de remplissage et la réponse ne dépend plus de
la question. Le scoring par logits, lui, lit la dernière position réelle : il tolère
le padding à droite. Les deux cas ne se corrigent pas de la même façon.

**Liste de langues.** `--langs` attend des virgules, pas des espaces : `"eng_Latn
fra_Latn"` est une seule langue inexistante et le run sort avec `total=0`.

## Piège de reproduction

`data/prepare_belebele.py` convertit `correct_answer_num` (base 1) en indice base 0.
Sans cette conversion, `options[gold_index]` sort du tableau et toutes les mesures
de confiance sur l'option dorée sont fausses. Le test
`test_belebele_alignment_invariants` le détecte.
