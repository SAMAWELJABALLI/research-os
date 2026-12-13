# Plan d'installation, étape par étape

**Périmètre** : tout se fait dans `~/research/research-os`. Aucune commande hors de
ce dossier sans accord explicite.

Rien n'est exécuté avant ta validation. Chaque phase a un **critère de succès**
explicite et un **retour arrière**. Si une porte échoue, on s'arrête : on ne
« contourne » pas un test de validation, on diagnostique.

Ordre de grandeur total : **3 à 5 heures** pour les phases P0–P4, puis le travail
scientifique lui-même (P5–P8), qui n'est pas de l'installation.

---

## P0 — Audit de ta machine (lecture seule, 15 min)

Je ne peux pas inspecter ton MacBook depuis ici. Le script `scripts/audit_mac.sh`
ne fait que lire : version de macOS, puce, mémoire, disque libre, outils déjà
présents, modèles déjà téléchargés, accès réseau.

```bash
bash scripts/audit_mac.sh | tee audit-$(date +%F).txt
```

Ce qu'on cherche dans la sortie :

| Question | Pourquoi c'est décisif |
|---|---|
| macOS ≥ 14 ? | MLX et Ollama récents en dépendent |
| Espace libre ≥ 40 Go ? | modèles (5–9 Go chacun) + données + TeX |
| `xcode-select -p` répond ? | prérequis de Homebrew et de certains builds Python |
| `ollama`, `docker`, `brew`, `uv`, `node` déjà là ? | évite les doublons et les conflits de version |
| `~/.ollama/models` et `~/.cache/huggingface` : taille ? | tu as peut-être déjà des modèles |
| Accès à `huggingface.co`, `aclanthology.org`, `api.crossref.org` ? | si le réseau universitaire filtre, il faut le savoir avant |

**Porte P0** : je reçois le fichier `audit-*.txt`. Aucune modification avant.

---

## P1 — Socle : sauvegarde, Git, outils de base (45 min)

### 1.1 Sauvegarde et point de retour

```bash
brew bundle dump --file=~/Brewfile-before-research-os.txt --force 2>/dev/null || true
system_profiler SPHardwareDataType > ~/hardware-before.txt
```

Si Time Machine n'est pas actif, l'activer avant toute installation.

### 1.2 Homebrew, Git, uv, Node

```bash
xcode-select -p || xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install git uv node
```

`uv` remplace conda/pip/venv. `node` est nécessaire pour Agent Canvas.

### 1.3 Le dépôt, tout de suite

C'est la correction directe du défaut le plus coûteux de la session précédente :
aucun commit, donc aucune sauvegarde.

```bash
mkdir -p ~/research && cd ~/research
git init research-os && cd research-os
git commit --allow-empty -m "chore: init"
# puis un dépôt privé distant (GitHub/GitLab) et :
git remote add origin <url>
git push -u origin main
```

**Porte P1** : `brew --version`, `uv --version`, `git --version` répondent ;
un commit vide est poussé sur le dépôt distant.

**Retour arrière** : `brew bundle` depuis le fichier sauvegardé ; le dépôt se
supprime sans effet sur le système.

---

## P2 — Modèles locaux (45 min, dont ~10 Go de téléchargement)

```bash
brew install ollama
```

Configuration persistante du contexte (indispensable : à 4 096 tokens, le prompt
système d'OpenHands ne rentre même pas et l'agent se comporte comme un chatbot) :

```bash
launchctl setenv OLLAMA_CONTEXT_LENGTH 32768
launchctl setenv OLLAMA_KEEP_ALIVE -1
```

Puis, dans un terminal dédié :

```bash
ollama serve
```

Dans un autre :

```bash
ollama pull qwen3:4b     # ~2,5 Go, agent par défaut
ollama pull qwen3:8b     # ~5,2 Go, pour les tâches difficiles (contexte réduit)
```

Vérification de l'endpoint et du contexte :

```bash
curl -s http://localhost:11434/v1/models | head
ollama run qwen3:4b "Réponds uniquement par OK" 
```

**Porte P2** : `/v1/models` liste les deux modèles ; une génération répond en moins
de 30 s ; `ollama ps` montre un contexte ≥ 24k.

**Retour arrière** : `brew uninstall ollama && rm -rf ~/.ollama`.

**Attention** : à ce stade, on n'installe pas de modèle de recherche (plan 2). Le
budget mémoire ne permet pas de tout garder chargé.

---

## P3 — Agent principal (45 min)

```bash
npm install -g @openhands/agent-canvas
agent-canvas            # ouvre http://localhost:8000
```

Première configuration, dans l'ordre :

1. **Modèle local** — type « custom / OpenAI-compatible » :
   - modèle : `openai/qwen3:4b`
   - base URL : `http://localhost:11434/v1`
   - clé : `local-llm` (valeur bidon, Ollama ne la vérifie pas)
   - contexte : 32768
   (si le préfixe `openai/` pose problème, LiteLLM accepte aussi `ollama_chat/qwen3:4b`
   avec la même base URL — on teste les deux, on garde celui qui marche.)
2. **Profil secondaire** — API gratuite, à n'utiliser qu'en secours, et dont chaque
   usage est noté dans `DECISIONS.md`.
3. **Workspace** : `~/research/research-os`.
4. **Skills** : copier `.agents/skills/` dans le dépôt.

Test de fumée (le seul test qui compte) :

> « Crée `hello.py` qui affiche la somme de 1 à 10, exécute-le, et montre la sortie. »

Si l'agent n'appelle pas l'outil terminal, ou invente la sortie, on ne va pas plus
loin : c'est un problème de modèle ou de contexte, pas de configuration.

**Porte P3** : l'agent crée réellement le fichier, l'exécute, et la sortie affichée
correspond à l'exécution réelle (vérifiable à la main dans le terminal).

**Retour arrière** : `npm uninstall -g @openhands/agent-canvas`.

---

## P4 — Environnement scientifique (2 h)

### 4.1 Projet Python

Le dépôt déclare déjà ses dépendances (`pyproject.toml`, `uv.lock`) : on synchronise,
on n'invente pas une liste.

```bash
cd ~/research/research-os
uv sync --extra mlx            # palier A : MLX seul, torch n'est pas installé
# palier B, sur GPU : uv sync --extra mlx --extra transformers
```

Les extras sont séparés à dessein : `--extra mlx` n'installe pas torch, et le
runner s'importe sans torch (vérifié). Le moteur d'inférence se choisit à
l'exécution, pas à l'installation.

**Règle de précision** : bf16 uniquement. Les paliers A et B mesurent des
probabilités, et la quantification déplace exactement cette quantité
(pré-enregistrement §6.5).

Vérification de l'accélération matérielle :

```bash
uv run python - <<'PY'
import mlx.core as mx, time
a = mx.random.normal((2048, 2048)); b = mx.random.normal((2048, 2048))
mx.eval(a @ b)
t = time.time()
for _ in range(10): mx.eval(a @ b)
print("device:", mx.default_device(), "GFLOPS:", round(10*2*2048**3/(time.time()-t)/1e9, 1))
PY
```

### 4.2 LaTeX

```bash
brew install --cask mactex-no-gui
brew install --cask font-amiri font-noto-sans-devanagari
eval "$(/usr/libexec/path_helper)"
```

MacTeX no-GUI plutôt que BasicTeX : le papier contient de l'arabe et du devanagari,
donc il faut lualatex + fontspec + bidi, et ces paquets se cassent en silence sur
une installation partielle. 5,7 Go contre une demi-journée de débogage.

**Porte** : `lualatex --version` répond, et un document minimal avec `fontspec` et
du texte arabe compile.

### 4.3 Données

```bash
uv run python data/download.py --dataset belebele
uv run python data/prepare_belebele.py 400
uv run python data/validate_data.py
```

Ce sont les scripts récupérés de la session précédente : les relancer est aussi le
meilleur test de restauration. On doit retrouver **171 items valides** et un rapport
d'alignement à 900/900. Si ce n'est pas le cas, quelque chose a changé côté dataset
et il faut le documenter (la révision HF de Belebele est `c8e56b6f`).

### 4.4 Pilote de performance

Les arguments sont ceux du script, pas ceux qu'on aimerait qu'il ait :

```bash
uv run python src/inference/run.py \
    --model_id <palier A, ex. Qwen/Qwen2.5-3B-Instruct> \
    --model_short qwen25-3b \
    --task pilot --backend mlx --langs eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva
uv run python experiments/E0_pilot/run.py
```

`E0_pilot` donne π̂ avec son intervalle, la vitesse mesurée, la mémoire de pointe
et la projection de durée du palier A. Rien de tout cela n'est estimé à la main.

**Contrôle mémoire** : `timing__pilot__*.json` porte `peak_memory_gb`,
`memory_budget_gb` (12 Go sur 16) et `memory_margin_gb`. Une marge négative
signifie que le modèle ne tient pas : on change de modèle, pas de budget.

**Parité des moteurs** : avant tout run, `uv run pytest tests/test_backend_parity.py -q`
compare MLX et transformers en bf16 sur 5 items (tolérance 1e-2, argmax identique).
Si ce test échoue, aucun résultat n'est produit.

**Porte P4** : 171 items reconstruits, rapport d'alignement identique, parité des
moteurs vérifiée, temps par item et mémoire de pointe mesurés dans
`PROJECT_STATUS.md`, et un PDF vide mais valide produit par `lualatex`.

**Retour arrière** : supprimer le venv `.venv` et `data/` ; rien de système.

---

## P5 — Restauration et pré-enregistrement (1 jour)

1. Copier `prior_work/polylens_snapshot/` dans `research-os/` (le code est bon, il
   a tourné).
2. **Supprimer ou vider** `00_abstract.tex`, `07_discussion.tex`, `09_conclusion.tex` :
   ils affirment des résultats inexistants.
3. Créer `06_results.tex` vide (sinon le document ne compile pas).
4. Écrire `PREREGISTRATION.md` : hypothèses, métriques, seuils, ce qui compte comme
   échec, taille d'échantillon, tests statistiques. Puis le hacher et le commiter.
5. Écrire `CLAIMS.yaml` avec les affirmations **prévues** (elles seront vérifiées
   plus tard, pas avant).
6. Faire compiler un PDF vide mais valide : c'est le test que la chaîne LaTeX
   fonctionne avant d'avoir du contenu.

**Porte P5** : `make paper` produit un PDF ; `git log` montre un commit
`preregistration: frozen` ; le hash du pré-enregistrement est noté dans
`PROJECT_STATUS.md`.

---

## P6 — Expériences (1 à 2 jours de calcul, en plusieurs nuits)

Découpage en vagues, chacune avec un gel Git :

| Vague | Contenu | Durée estimée | Gel |
|---|---|---|---|
| V1 | 1 modèle, 1 langue, 50 items — validité du pipeline | 30 min | `results/v0-pilot` |
| V2 | 1 modèle, 5 langues, 171 items, conditions A/B | 3–5 h | `results/v1` |
| V3 | 3 modèles restants, 120 items | 8–12 h | `results/v2` |
| V4 | ablations (extraction de confiance, sous-ensembles de langues) | 3–4 h | `results/v3` |

Règles : jamais deux runs en parallèle sur 16 Go ; checkpoint après chaque batch ;
`results/LEDGER.jsonl` écrit à chaque fin de run ; `git push` après chaque vague.

**Porte P6** : chaque vague a un manifeste, un tag, et un `exit_code` complet. Les
runs échoués sont conservés.

---

## P7 — Analyse (3 à 5 jours)

- E1–E6 sur les données gelées, pas avant.
- `make tables figures` régénère tout depuis `results/raw`.
- Recalcul indépendant de trois métriques clés par un second script (protection
  contre l'erreur de signe ou d'index, comme le `gold_index` base 1 de la session
  précédente).
- Remplir `CLAIMS.yaml` avec les valeurs réellement obtenues.

**Porte P7** : `make verify-claims` passe ; aucun tableau ne contient de valeur
absente des CSV.

---

## P8 — Rédaction, revue, empaquetage (5 à 10 jours)

- Écrire les sections dans l'ordre : résultats → discussion → limites → intro →
  related work → résumé. Le résumé en dernier, jamais en premier.
- Trois relectures simulées, puis corrections.
- Compilation, contrôle de la limite de 8 pages, vérification des références.
- `bash scripts/package.sh` : archive, extraction dans un répertoire propre,
  compilation, SHA-256.

**Porte P8** : l'archive extraite ailleurs compile et reproduit les tableaux.

---

## Calendrier réaliste

| Jalon | Date | Commentaire |
|---|---|---|
| Installation terminée (P0–P4) | ~2026-12-16 | 3–5 h de travail effectif |
| Pré-enregistrement gelé (P5) | ~2026-12-18 | dépend de tes décisions de §4 |
| Expériences terminées (P6) | ~2026-12-24 | nuits |
| Analyse terminée (P7) | ~2026-12-31 | |
| Manuscrit complet (P8) | ~2027-01-10 | **après** la date limite ARR du 4 janvier |

Conclusion honnête : le cycle ARR de janvier 2027 (soumission le 4 janvier) n'est
pas atteignable avec ce niveau d'exigence. Le cycle suivant (vraisemblablement mars
2027, dates non publiées au 13/12/2026) l'est. Voir `docs/04_decisions_a_prendre.md`.

---

## Ce que je ne ferai pas sans ton accord explicite

- Installer quoi que ce soit (Homebrew, Ollama, npm, TeX).
- Télécharger un modèle de plus de 5 Go.
- Créer un dépôt distant ou pousser du code.
- Lancer une campagne d'expériences de plus d'une heure.
- Écrire ou modifier `PREREGISTRATION.md` après gel.
- Utiliser une API externe, même gratuite.

Et ce que je ne ferai jamais, même avec ton accord : inventer un résultat, une
citation, une annotation humaine ou une exécution.
