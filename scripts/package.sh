#!/bin/bash
# Build the submission archive and verify it.
#
#   bash scripts/package.sh
#
# Produces POLYLENS_ACL2027_Submission_Package.zip in the repository root, extracts it
# into a clean temporary directory, checks that the manuscript source, the compiled PDF,
# the data scripts and the result tables are all present, and prints the SHA-256.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
NAME="POLYLENS_ACL2027_Submission_Package"
OUT="${ROOT}/${NAME}.zip"

rm -f "$OUT"
zip -r -q "$OUT" . \
  -x ".git/*" \
  -x "*/__pycache__/*" -x "*.pyc" \
  -x "data/raw/*" \
  -x ".pytest_cache/*" \
  -x "paper/*.aux" -x "paper/*.log" -x "paper/*.out" -x "paper/*.blg" \
  -x "paper/*.bbl" -x "paper/*.fls" -x "paper/*.fdb_latexmk" -x "paper/*.synctex.gz" \
  -x "*.zip"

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
  LICENSE \
  CITATION.cff \
  requirements.txt \
  PROJECT_STATUS.md \
  data/download.py \
  data/prepare_belebele.py \
  data/construct_linguafide_qa.py \
  data/validate_data.py \
  data/LINGUAFIDE_QA_DATASET_CARD.md \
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
