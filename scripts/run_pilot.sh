#!/usr/bin/env bash
# Pilote de scoring (§6.2) : 23 items hors benchmark, 5 langues, fp32, MLX.
# Par modèle : contrôle du tokenizer, parité fp32 des moteurs, puis pilote.
# Un modèle qui échoue est arrêté et signalé ; les suivants sont quand même testés.
# Relancer le script reprend là où il s'est arrêté. Il ne touche pas aux 171 items.
#
#   bash scripts/run_pilot.sh
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/logs results/raw
failed=""

pilot() {
    local id=$1 short=$2 start
    local raw="results/raw/pilot__${short}.jsonl"
    if [ -f "$raw" ] && [ "$(wc -l < "$raw")" -eq 115 ]; then
        echo "déjà terminé : 115 lignes"; return 0
    fi
    uv run --no-sync python scripts/check_model.py "$id" || return 1
    PARITY_MODEL="$id" uv run --no-sync pytest tests/test_backend_parity.py -q -s -k fp32 \
        || return 1
    start=$(date +%s)
    local status=ok code=0
    uv run --no-sync python src/inference/run.py --model_id "$id" --model_short "$short" \
        --task pilot --backend mlx --dtype float32 || { code=$?; status=failed; }
    uv run --no-sync python scripts/ledger.py --model_id "$id" --model_short "$short" \
        --task pilot --backend mlx --device gpu --subset pilot --status "$status" \
        --exit_code "$code" --langs eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva \
        --duration_s $(( $(date +%s) - start ))
    if [ "$code" -ne 0 ]; then
        echo "--- diagnostic : jetons les plus probables"
        uv run --no-sync python scripts/check_model.py "$id" --next
    fi
    return "$code"
}

for pair in "Qwen/Qwen2.5-0.5B-Instruct:qwen25-0.5b" \
            "Qwen/Qwen2.5-1.5B-Instruct:qwen25-1.5b" \
            "utter-project/EuroLLM-1.7B-Instruct:eurollm-1.7b" \
            "meta-llama/Llama-3.2-1B-Instruct:llama32-1b"; do
    short=${pair##*:}
    echo; echo "=== ${short} ==="
    pilot "${pair%%:*}" "$short" || { failed="$failed $short"; echo "!!! ${short} : ÉCHEC"; }
done

# Un fichier vide laissé par un arrêt précoce ferait échouer l'analyse.
find results/raw -name 'pilot__*.jsonl' -size 0 -delete
echo; uv run --no-sync python experiments/E0_pilot/run.py || failed="$failed analyse"
echo
if [ -n "$failed" ]; then echo "PILOTE TERMINÉ AVEC ÉCHEC :$failed"; exit 1; fi
echo "PILOTE TERMINÉ"
