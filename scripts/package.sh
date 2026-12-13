#!/bin/bash
# Build the submission archive and verify it.
#
#   bash scripts/package.sh
#
# Produces LINGUAFIDE_ACL2027_Package.zip in the repository root, extracts it into a
# clean temporary directory, checks that the manuscript source, the compiled PDF, the
# data scripts and the result tables are all present, and prints the SHA-256.
#
# This is the named release archive. For the double-blind submission, use
# scripts/anonymize.sh, which strips the identity and verifies that nothing remains.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
NAME="LINGUAFIDE_ACL2027_Package"
OUT="${ROOT}/${NAME}.zip"

rm -f "$OUT"
zip -r -q "$OUT" . \
  -x ".git/*" \
  -x "*/__pycache__/*" -x "*.pyc" \
  -x "data/raw/*" \
  -x "submission/*" -x "archive_events/*" -x "prior_work/*" \
  -x ".pytest_cache/*" \
  -x "paper/*.aux" -x "paper/*.log" -x "paper/*.out" -x "paper/*.blg" \
  -x "paper/*.bbl" -x "paper/*.fls" -x "paper/*.fdb_latexmk" -x "paper/*.synctex.gz" \
  -x "*.zip"

if grep -q 'family-names: "NOM"' CITATION.cff 2>/dev/null; then
  echo "avertissement : CITATION.cff contient encore le placeholder NOM" >&2
fi
echo "archive: $OUT"
ls -lh "$OUT"

TMP="$(mktemp -d)"
unzip -q "$OUT" -d "$TMP"
echo "--- extracted to $TMP"

fail=0
for f in \
  paper/main.tex \
  paper/references.bib \
  paper/main.pdf \
  README.md \
  CITATION.cff \
  pyproject.toml \
  uv.lock \
  PROJECT_STATUS.md \
  data/download.py \
  data/prepare_belebele.py \
  data/construct_linguafide_qa.py \
  data/validate_data.py \
  data/DATASET_CARD.md \
  data/README.md \
  data/metadata/pilot_split.json \
  PREREGISTRATION.md \
  PREREGISTRATION.sha256 \
  src/inference/run.py \
  scripts/make_tables.py \
  scripts/make_figures.py \
  research/literature_review.md \
  research/novelty_analysis.md \
  research/internal_review.md \
  tests/test_metrics.py ; do
  if [ -e "$TMP/$f" ]; then echo "ok   $f"; else echo "MISS $f"; fail=1; fi
done

ntex=$(ls "$TMP"/paper/sections/*.tex 2>/dev/null | wc -l)
nfig=$(ls "$TMP"/paper/figures/*.pdf 2>/dev/null | wc -l)
ntab=$(ls "$TMP"/paper/tables/*.tex 2>/dev/null | wc -l)
echo "sections=$ntex figures=$nfig tables=$ntab"
[ "$ntex" -ge 10 ] || { echo "MISS sections"; fail=1; }
[ "$nfig" -ge 3 ]  || { echo "MISS figures"; fail=1; }
[ "$ntab" -ge 3 ]  || { echo "MISS tables"; fail=1; }

rm -rf "$TMP"
if [ "$fail" -ne 0 ]; then
  echo "PACKAGE INCOMPLETE"
  exit 1
fi
echo "--- sha256"
sha256sum "$OUT" | tee "${ROOT}/${NAME}.sha256"
echo "PACKAGE OK"
