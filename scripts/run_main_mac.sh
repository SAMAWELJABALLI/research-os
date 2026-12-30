#!/usr/bin/env bash
# Inférence principale manquante (étape 5), fp32, MLX. À lancer APRÈS l'accord du
# porteur de projet : ce n'est pas un test.
#
#   bash scripts/run_main_mac.sh qwen           # affiche le plan, ne lance rien
#   bash scripts/run_main_mac.sh qwen --lancer  # lance ; relancer reprend où il s'est arrêté
#   (eurollm à la place de qwen : troisième modèle, décision en attente, DECISIONS.md)
#
# Ne calcule aucune analyse. Les commits des modèles sont ceux du pilote.
# Chaque run s'arrête au double de l'estimation du pilote (§9).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
LANGS=eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva
Q05="Qwen/Qwen2.5-0.5B-Instruct qwen25-0.5b 7ae557604adf67be50417f59c2c2f167def9a775 0.186"
Q15="Qwen/Qwen2.5-1.5B-Instruct qwen25-1.5b 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 0.551"
EUR="utter-project/EuroLLM-1.7B-Instruct eurollm-1.7b c80a5819502087c7804719bdd49ea3532e43c551 0.622"
which=${1:-}; go=${2:-}; total=0; failed=""

run() {  # id court commit s/item tâche sous-ensemble conditions lignes
    local id=$1 short=$2 rev=$3 spi=$4 task=$5 subset=$6 conds=$7 n=$8 est start code=0 status=ok
    est=$(awk "BEGIN{printf \"%d\", $spi*$n}"); total=$((total + est))
    echo; echo "=== $short / $task / $subset / $conds : $n lignes, ~$((est / 60 + 1)) min ==="
    [ "$go" = "--lancer" ] || return 0
    start=$(date +%s)
    uv run --no-sync python src/inference/run.py --model_id "$id" --model_short "$short" \
        --revision "$rev" --task "$task" --subset "$subset" --conditions "$conds" \
        --n_items 400 --langs "$LANGS" --backend mlx --dtype float32 \
        --max_seconds $((2 * est)) || { code=$?; status=failed; failed="$failed $short/$task/$subset"; }
    uv run --no-sync python scripts/ledger.py --model_id "$id" --model_short "$short" \
        --task "$task" --backend mlx --device gpu --subset "$subset" --status "$status" \
        --exit_code "$code" --langs "$LANGS" --duration_s $(( $(date +%s) - start )) \
        --note "conditions $conds"
}

case "$which" in
qwen)
    run $Q15 evidence retained A,B,C 2565  # E4, H4
    run $Q15 main excluded A 1145          # E7, biais de sélection
    run $Q05 main excluded A 1145 ;;
eurollm)
    run $EUR main retained A 855           # E1-E3, H1-H3
    run $EUR evidence retained A,B,C 2565
    run $EUR main excluded A 1145 ;;
*) echo "usage : bash scripts/run_main_mac.sh qwen|eurollm [--lancer]"; exit 2 ;;
esac

echo
if [ "$go" != "--lancer" ]; then
    echo "Total estimé : ~$((total / 60)) min. Rien n'a été lancé (ajouter --lancer)."
elif [ -n "$failed" ]; then echo "TERMINÉ AVEC ÉCHEC :$failed"; exit 1
else echo "RUNS TERMINÉS"; fi
