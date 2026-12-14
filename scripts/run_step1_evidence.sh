#!/usr/bin/env bash
# Étape 1 : 0,5B, condition A + B + C, langue par langue, reprise automatique.
#
# run.py saute les (item, langue, condition) déjà écrits : relancer le script après
# une coupure reprend là où il s'est arrêté. Chaque langue est journalisée dans le
# LEDGER puis commitée, pour que le dépôt porte l'état réel à tout instant.
#
#   bash scripts/run_step1_evidence.sh            # les cinq langues
#   LANGS="hin_Deva" bash scripts/run_step1_evidence.sh
set -u
cd "$(dirname "$0")/.." || exit 1

LANGS=${LANGS:-"eng_Latn fra_Latn arb_Arab spa_Latn hin_Deva"}
ID=${ID:-Qwen/Qwen2.5-0.5B-Instruct}
SHORT=${SHORT:-qwen25-0.5b}
TASK=evidence
CONDS=${CONDS:-A,B,C}
RAW="results/raw/${TASK}__${SHORT}.jsonl"

mkdir -p results/logs

for lang in $LANGS; do
    start=$(date +%s)
    echo "=== ${SHORT} / ${lang} / ${CONDS} ==="
    uv run --extra transformers python src/inference/run.py \
        --model_id "$ID" --model_short "$SHORT" --task "$TASK" \
        --conditions "$CONDS" --n_items 400 --langs "$lang" \
        --dtype float32 --backend transformers --device cpu --threads 4 \
        --batch_size 8 \
        > "results/logs/run__${SHORT}__${TASK}__${lang}.log" 2>&1
    code=$?
    dur=$(( $(date +%s) - start ))
    status=ok; [ $code -ne 0 ] && status=failed
    python scripts/ledger.py --model_id "$ID" --model_short "$SHORT" \
        --langs "$lang" --subset all --status "$status" --exit_code "$code" --duration_s "$dur" \
        --task "$TASK" 2>/dev/null || true
    echo "[${SHORT} ${lang}] ${status} en ${dur}s"

    if [ -f "$RAW" ]; then
        n=$(wc -l < "$RAW")
        git add "$RAW" "results/logs/meta__${TASK}__${SHORT}.json" 2>/dev/null
        git commit -q -m "étape 1 : ${SHORT} ${lang} en fp32, ${CONDS} (${n} lignes au total)" \
            > /dev/null 2>&1
        echo "[commit] ${n} lignes dans ${RAW}"
    fi
    [ $code -ne 0 ] && exit 1
done
echo "étape 1 terminée"
