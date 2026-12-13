#!/usr/bin/env bash
# Runs principaux du palier A, en fp32 (§6.5).
#
# Deux modèles, cinq langues, les 171 items retenus. Chaque run écrit dans
# results/raw/ et reprend là où il s'est arrêté : relancer la commande ne refait
# pas le travail déjà fait.
#
#   bash scripts/run_tier_a_fp32.sh              # tout
#   bash scripts/run_tier_a_fp32.sh qwen25-0.5b  # un modèle
set -u
cd "$(dirname "$0")/.." || exit 1

LANGS="eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva"

run_one() {
    local id=$1 short=$2
    echo "=== $short ($id) en fp32 ==="
    uv run --extra transformers python src/inference/run.py \
        --model_id "$id" --model_short "$short" --task main \
        --n_items 400 --subset retained --langs "$LANGS" \
        --dtype float32 --backend transformers --device auto || return 1
}

case "${1:-all}" in
    qwen25-0.5b) run_one Qwen/Qwen2.5-0.5B-Instruct qwen25-0.5b ;;
    qwen25-1.5b) run_one Qwen/Qwen2.5-1.5B-Instruct qwen25-1.5b ;;
    all)
        run_one Qwen/Qwen2.5-0.5B-Instruct qwen25-0.5b || exit 1
        run_one Qwen/Qwen2.5-1.5B-Instruct qwen25-1.5b || exit 1
        ;;
    *) echo "usage: $0 [all|qwen25-0.5b|qwen25-1.5b]"; exit 2 ;;
esac

echo
echo "Terminé. Ensuite :"
echo "  uv run python experiments/E1_calibration/run.py"
echo "  uv run python scripts/make_tables.py"
