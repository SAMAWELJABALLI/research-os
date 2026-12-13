# Audit des solutions gratuites (état au 2026-12-13)

Tout ce qui suit a été vérifié aujourd'hui, à la source, sauf mention contraire.
Les offres « gratuites » changent vite : deux exemples mesurés dans cette session —
GitHub Models a été retiré le 30 juillet 2026, et le quota de recherche web Tavily
était déjà épuisé dans la session archivée comme dans celle-ci.

---

## 1. Agent et orchestration

| Outil | Statut | Ce qu'il apporte | Limite | Verdict |
|---|---|---|---|---|
| **OpenHands Agent Canvas** | Open source, gratuit | Agent principal, interface web locale, profils de modèles, skills, MCP, sous-agents, automations, agents ACP | Le backend local tourne avec tes droits (pas d'isolation) ; l'app desktop macOS n'est pas signée | **Retenu** |
| OpenHands CLI | **Plus maintenu** (vérifié dans la doc) | — | Legacy | Écarté |
| **OpenCode** | Open source, gratuit | Agent de code en terminal, desktop ou web ; se branche dans Agent Canvas via ACP | Qualité dépendante du modèle local | **Retenu comme second agent** |
| Aider | Open source, gratuit | Édition git-native, petits diffs, très prévisible | Pas d'interface de suivi de projet | Option |
| Cline / Roo Code | Open source, gratuit | Extensions VS Code, bon contrôle des permissions | Nécessite VS Code, moins adapté aux longues tâches | Option |
| Goose (Block) | Open source, gratuit | Agent local extensible (MCP) | Écosystème plus jeune | Option |
| CrewAI / LangGraph / AutoGen | Open source, gratuit | Orchestration multi-agents | Complexité, comportements non déterministes, difficile à auditer ; n'améliore pas la qualité du modèle | **Écarté** |
| ChatGPT Plus / Claude Pro | Payant | — | Hors budget | Écarté |

Raison de l'écartement des frameworks multi-agents : avec un modèle local de 4–8 B,
la limite est la fiabilité des appels d'outils, pas l'orchestration. Ajouter des
agents qui se parlent multiplie les points de défaillance et rend la trace illisible.
Les « agents spécialisés » seront donc des **skills + consignes + scripts de
vérification**, pas des processus autonomes.

---

## 2. Serveurs de modèles locaux (Apple Silicon)

| Outil | Statut | Points vérifiés | Verdict |
|---|---|---|---|
| **Ollama** | Gratuit, open source | Propulsé par **MLX** sur Apple Silicon (aperçu public depuis mars 2026) ; endpoint compatible OpenAI ; `OLLAMA_CONTEXT_LENGTH` doit être monté à ≥ 22 000 sinon l'agent ne fonctionne pas | **Retenu** (agent) |
| **LM Studio** | Gratuit (application propriétaire) | C'est la voie recommandée par la doc OpenHands ; MLX ; réglage du contexte et du Flash Attention dans l'UI | Alternative si Ollama pose problème |
| llama.cpp | Gratuit, open source | Contrôle total, quantification du cache KV (`-ctk q8_0`), le plus économe en mémoire | Recours si la mémoire manque |
| **mlx-lm** | Gratuit, open source (vérifié : 0.32.2, dépendance `mlx` Darwin) | Accès direct aux logits en Python, plus rapide que PyTorch-MPS sur M3 | **Retenu** (plan science) |
| vLLM / SGLang | Gratuit | Optimisés CUDA/Linux | Inadapté à macOS |

---

## 3. Calcul scientifique

| Option | Coût | Ce qu'elle permet | Limite décisive |
|---|---|---|---|
| **M3 + mlx-lm / PyTorch-MPS** | 0 € | Modèles ≤ 4 B en bf16, scoring de plusieurs milliers d'items | Lent ; 16 Go partagés avec l'agent |
| Kaggle Notebooks | 0 € | GPU T4 ×2, quota hebdomadaire (à revérifier à l'inscription) | Sessions tuées, pas de persistance, upload de code par dataset |
| Colab gratuit | 0 € | T4 16 Go, sessions courtes | Quotas flous, déconnexions, pas de gros disque |
| Cluster universitaire (LaBRI / mésocentre) | 0 € si accès | A100/V100, ce qui changerait l'échelle des modèles | **À demander** — c'est la seule voie pour des modèles ≥ 8 B non quantifiés |
| API gratuites (Gemini, Groq…) | 0 € | Modèles plus gros | **Pas de logits exploitables en général** → seulement de la confiance verbalisée, donc un autre protocole |

### La contrainte que personne n'avait formulée

Une étude sur la **calibration** a besoin de probabilités non quantifiées. Un modèle
4 bits ne donne pas les mêmes distributions qu'un modèle bf16 : la quantification
déforme précisément la quantité mesurée. Donc :

- **Recherche locale** : modèles ≤ 4 B en bf16/fp16 (8 Go de poids au maximum).
- **Modèles ≥ 8 B en bf16** : 16 Go de poids → ne tiennent pas sur 16 Go de mémoire
  unifiée. Il faut soit un GPU (Kaggle, cluster), soit de la quantification (et alors
  il faut une étude de sensibilité à la quantification), soit une API (et alors il
  faut abandonner la confiance par logits).

C'est un arbitrage scientifique, pas un détail d'installation, et il doit être écrit
noir sur blanc dans l'article.

---

## 4. Littérature scientifique

| Ressource | Statut | Usage | Remarque |
|---|---|---|---|
| **Bibliographie complète de l'ACL Anthology** (`aclanthology.org/anthology.bib.gz`) | Gratuit, sans clé | Source de vérité pour tout ce qui est ACL/NAACL/EMNLP/EACL/COLING/TACL | 139 725 entrées, testé avec succès dans la session archivée |
| **Crossref** | Gratuit, sans clé | DOI, titres, venues, auteurs | A fonctionné quand tout le reste était bloqué |
| **OpenAlex** | Clé gratuite, budget 1 $/jour | Graphe de citations, métadonnées | Sans clé : budget partagé par IP, épuisable |
| Semantic Scholar | Clé gratuite | Recherche, recommandations, citations | 429 fréquents sans clé |
| arXiv API | Gratuit | Preprints | 429 fréquents ; espacer les requêtes |
| DBLP | Gratuit | Bibliographie informatique, très propre | Pas d'abstract |
| OpenReview API | Gratuit | **Les reviews** — utile pour calibrer le niveau attendu | — |
| Unpaywall / CORE | Clé gratuite | Textes intégraux en accès ouvert | Couverture partielle |
| **Zotero + Better BibTeX** | Gratuit, open source | Gestion et export `.bib` automatique | À préférer à un `.bib` écrit à la main |
| Google Scholar (scraping) | — | — | Contraire aux conditions d'utilisation |
| Scopus / Web of Science | Payant | — | Hors budget |

---

## 5. Rédaction et compilation

| Outil | Statut | Remarque |
|---|---|---|
| **TinyTeX** | Gratuit | ~200 Mo contre 5–7 Go pour MacTeX ; `tlmgr install` à la demande |
| latexmk + bibtex | Gratuit | Compilation reproductible en une commande |
| Fichiers de style ACL officiels (`acl-org/acl-style-files`) | Gratuit | **Épingler un commit** : le style évolue |
| LuaLaTeX + fontspec + Amiri / Noto | Gratuit (OFL) | Nécessaire pour l'arabe et le devanagari ; pdflatex ne les façonne pas |
| LanguageTool | Gratuit, open source | Relecture grammaticale non générative — complète utilement un LLM |
| Overleaf gratuit | Gratuit | Compilation en ligne, utile en secours ; limite de temps de compilation |

---

## 6. API de LLM gratuites (usage auxiliaire uniquement)

| Fournisseur | Statut vérifié | Usage raisonnable | Risque |
|---|---|---|---|
| Google AI Studio (Gemini) | Palier gratuit existant, quotas par modèle affichés dans AI Studio, explicitement « non garantis » | Relecture, résumés, aide au codage | Dérive de version, quotas, données possiblement utilisées |
| Groq | Palier gratuit, limites par modèle | Tâches rapides, classification | Idem |
| Mistral (palier « Experiment ») | À vérifier à l'inscription | Aide rédactionnelle | Idem |
| OpenRouter (modèles `:free`) | Variable | Tests ponctuels | Disponibilité instable |
| Hugging Face Inference Providers | Crédits mensuels limités | Petits volumes | Idem |
| **GitHub Models** | **Retiré le 30 juillet 2026** | — | N'existe plus |
| **Tavily** | Quota épuisé (HTTP 432) | — | Inutilisable |

**Règle** : une API gratuite ne peut jamais porter un résultat principal. Elle peut
aider à écrire, à relire, à prototyper. Un résultat qui dépend d'un modèle dont la
version change sans préavis n'est pas reproductible, et un relecteur le verra.

---

## 7. Organisation et traçabilité

| Outil | Statut | Usage |
|---|---|---|
| Git + dépôt privé distant | Gratuit | **Non négociable** : c'est ce qui a manqué (§7.1 du compte rendu) |
| `uv` | Gratuit | Environnements Python reproductibles, un seul binaire |
| pytest | Gratuit | Tests des métriques et des transformations de données |
| Makefile / `just` | Gratuit | Un seul point d'entrée : `make data run tables paper verify` |
| Registre JSONL maison | Gratuit | Journal d'expériences append-only, y compris les échecs |
| MLflow / W&B | Gratuit en local / palier gratuit en ligne | Surdimensionné ici ; le registre JSONL suffit |
| DVC | Gratuit | Utile seulement si les données dépassent quelques Go |

---

## 8. Budget mémoire réaliste sur 16 Go

Formule du cache KV (à retenir, elle explique tout) :

```
octets/token = 2 (K et V) × n_kv_heads × head_dim × octets_par_valeur × n_layers
Qwen3-8B / Qwen3-4B : 2 × 8 × 128 × 2 × 36 ≈ 144 Kio par token
→ 32 000 tokens ≈ 4,6 Gio de cache KV (en fp16)
```

| Scénario | Poids | Cache KV | macOS + apps | Total | Verdict |
|---|---|---|---|---|---|
| Agent Qwen3-4B Q4, contexte 32 k | 2,5 Go | 4,6 Go | 4 Go | ≈ 11 Go | Confortable |
| Agent Qwen3-8B Q4, contexte 32 k | 4,7 Go | 4,6 Go | 4 Go | ≈ 13,3 Go | Tendu |
| Agent Qwen3-8B Q4, contexte 16 k | 4,7 Go | 2,3 Go | 4 Go | ≈ 11 Go | Acceptable |
| Recherche 4B **bf16**, batch 8 | 8,0 Go | 0,7 Go | 4 Go | ≈ 13 Go | Possible, agent arrêté |
| Recherche 8B **bf16** | 16,0 Go | — | — | > 16 Go | **Impossible** |
| Agent 8B **et** recherche 4B bf16 en même temps | — | — | — | ≈ 20 Go | **Impossible** |

Conclusion opérationnelle : les deux plans (agent / science) **ne tournent jamais
ensemble**. On code avec l'agent, on ferme, on lance les expériences. C'est une
contrainte d'ordonnancement, pas seulement de configuration.

---

## 9. Ce que le « zéro euro » coûte réellement

| Poste | Coût financier | Coût en temps |
|---|---|---|
| Installation complète | 0 € | 3 à 5 h |
| Téléchargements (modèles, données, TeX) | 0 € | 10 à 20 Go de bande passante |
| Inférence locale | 0 € | 2 à 4 h par matrice complète (à mesurer) |
| Vérification manuelle des offres gratuites | 0 € | ~1 h, et à refaire tous les 6 mois |
| Validation humaine des données | 0 € si tu la fais toi-même | 200 items × 2 min ≈ 7 h |

Le vrai coût est le temps de l'expérimentateur, pas celui de la machine. Toute
l'architecture proposée vise à réduire le temps perdu (re-runs, données perdues,
chiffres incohérents) plutôt qu'à gagner des secondes d'inférence.
