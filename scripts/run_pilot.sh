#!/usr/bin/env bash
# Pilote de scoring (§6.2) : 23 items hors benchmark, 5 langues, fp32, MLX.
# Par modèle : contrôle du tokenizer, parité fp32 des moteurs, puis pilote.
# Le script s'arrête au premier échec. Il ne touche pas aux 171 items.
#
#   bash scripts/run_pilot.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs results/raw

for pair in "Qwen/Qwen2.5-0.5B-Instruct:qwen25-0.5b" \
            "Qwen/Qwen2.5-1.5B-Instruct:qwen25-1.5b" \
            "utter-project/EuroLLM-1.7B-Instruct:eurollm-1.7b"; do
    id=${pair%%:*}; short=${pair##*:}
    echo; echo "=== ${short} ==="
    uv run --no-sync python scripts/check_model.py "$id"
    PARITY_MODEL="$id" uv run --no-sync pytest tests/test_backend_parity.py -q -s -k fp32
    start=$(date +%s)
    uv run --no-sync python src/inference/run.py --model_id "$id" --model_short "$short" \
        --task pilot --backend mlx --dtype float32
    uv run --no-sync python scripts/ledger.py --model_id "$id" --model_short "$short" \
        --task pilot --backend mlx --device gpu --subset pilot --status ok \
        --langs eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva \
        --duration_s $(( $(date +%s) - start ))
done
echo; uv run --no-sync python experiments/E0_pilot/run.py
echo "PILOTE TERMINÉ"
