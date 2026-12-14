#!/usr/bin/env bash
# Test de format de la tâche verbalisée, sur les items du pilote (hors benchmark).
#
# L'exemple few-shot (bblp-0010) est exclu : le mesurer reviendrait à mesurer
# l'exemple. Le taux d'échec de format par langue et par modèle est un résultat
# (§12.3.3), pas un diagnostic interne.
#
#   bash scripts/run_pilot_format.sh
set -u
cd "$(dirname "$0")/.." || exit 1

LANGS=${LANGS:-"eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva"}
FEWSHOT=${FEWSHOT:-bblp-0010}

for pair in "Qwen/Qwen2.5-0.5B-Instruct:qwen25-0.5b" "Qwen/Qwen2.5-1.5B-Instruct:qwen25-1.5b"; do
    id=${pair%%:*}; short=${pair##*:}
    start=$(date +%s)
    echo "=== ${short} / pilote / verbalized ==="
    uv run --extra transformers python src/inference/run.py \
        --model_id "$id" --model_short "${short}-pilotvb" --task verbalized \
        --source pilot --exclude "$FEWSHOT" --langs "$LANGS" \
        --dtype float32 --backend transformers --device cpu --threads 4 \
        --batch_size 8 --max_new_tokens 40 \
        > "results/logs/run__${short}__pilotvb.log" 2>&1
    code=$?
    dur=$(( $(date +%s) - start ))
    echo "[${short} pilote] code=${code} en ${dur}s"
    [ $code -ne 0 ] && exit 1
done
echo "test de format terminé"
