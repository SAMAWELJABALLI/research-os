#!/usr/bin/env bash
# audit_mac.sh — lecture seule. Ne modifie rien, n'installe rien.
# Usage : bash scripts/audit_mac.sh | tee audit-$(date +%F).txt

line() { printf '%s\n' "------------------------------------------------------------"; }
have() { command -v "$1" >/dev/null 2>&1; }
say()  { printf '%-28s %s\n' "$1" "$2"; }

line
echo "AUDIT — $(date '+%Y-%m-%d %H:%M %Z')"
line

# --- Système -------------------------------------------------------------
say "macOS"        "$(sw_vers -productVersion 2>/dev/null || echo 'n/a')"
say "Build"        "$(sw_vers -buildVersion 2>/dev/null || echo 'n/a')"
say "Architecture" "$(uname -m)"
say "Modèle"       "$(sysctl -n hw.model 2>/dev/null || echo 'n/a')"
mem=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
say "Mémoire (Go)" "$mem"
say "Cœurs CPU"    "$(sysctl -n hw.ncpu 2>/dev/null || echo 'n/a')"
say "Disque libre" "$(df -h / | awk 'NR==2 {print $4" libres sur "$2}')"

# --- Prérequis de compilation -------------------------------------------
if xcode-select -p >/dev/null 2>&1; then
  say "Xcode CLT" "$(xcode-select -p)"
else
  say "Xcode CLT" "ABSENT — xcode-select --install requis"
fi

# --- Outils --------------------------------------------------------------
line
echo "OUTILS"
for c in brew git uv python3 pip3 node npm docker ollama conda julia R; do
  if have "$c"; then
    v=$("$c" --version 2>&1 | head -1)
    say "$c" "$v"
  else
    say "$c" "absent"
  fi
done

line
echo "LATEX"
for c in pdflatex lualatex latexmk tlmgr bibtex biber; do
  if have "$c"; then say "$c" "$("$c" --version 2>&1 | head -1)"; else say "$c" "absent"; fi
done

# --- Modèles et caches déjà présents ------------------------------------
line
echo "MODÈLES ET CACHES"
if have ollama; then
  echo "ollama list :"
  ollama list 2>/dev/null | sed 's/^/  /' || echo "  (serveur non démarré)"
else
  echo "ollama : non installé"
fi
for d in "$HOME/.ollama/models" "$HOME/.cache/huggingface" "$HOME/Library/Caches/huggingface"; do
  [ -d "$d" ] && say "$d" "$(du -sh "$d" 2>/dev/null | cut -f1)"
done
if have docker; then
  say "docker ps" "$(docker ps -q 2>/dev/null | wc -l | tr -d ' ') conteneur(s) actif(s)"
fi

# --- Espace disque par volume -------------------------------------------
line
echo "VOLUMES"
df -h / /System/Volumes/Data 2>/dev/null | sed 's/^/  /'

# --- Réseau (indispensable au projet) -----------------------------------
line
echo "RÉSEAU"
for u in https://huggingface.co https://aclanthology.org https://api.crossref.org https://ollama.com https://registry.npmjs.org; do
  code=$(curl -s -o /dev/null -m 8 -w '%{http_code}' "$u" 2>/dev/null || echo 'ERR')
  say "$u" "$code"
done

# --- Projets existants ---------------------------------------------------
line
echo "PROJETS EXISTANTS"
[ -d "$HOME/research" ] && ls -la "$HOME/research" | sed 's/^/  /' || echo "  ~/research absent"
for f in "$HOME/Brewfile" "$HOME/.zshrc"; do [ -f "$f" ] && say "$f" "présent ($(wc -l < "$f" | tr -d ' ') lignes)"; done

# --- Verdict -------------------------------------------------------------
line
echo "VERDICT"
[ "$mem" -ge 16 ] && echo "  mémoire : OK (>= 16 Go)" || echo "  mémoire : LIMITE (< 16 Go)"
avail=$(df -k / | awk 'NR==2 {print int($4/1048576)}')
[ "$avail" -ge 40 ] && echo "  disque  : OK (${avail} Go libres)" || echo "  disque  : INSUFFISANT (${avail} Go libres, 40 Go recommandés)"
line
echo "Fin de l'audit. Aucun fichier n'a été modifié."
