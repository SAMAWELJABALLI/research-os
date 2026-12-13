#!/usr/bin/env bash
# Produit la version anonymisée du matériel de soumission (ARR, double aveugle).
# L'identité est lue dans CITATION.cff ; le script échoue s'il en reste une trace.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/scripts/anonymize.py" "$@"
