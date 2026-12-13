#!/usr/bin/env bash
# Palier A, fp32, transformers sur CPU. Un lot par langue : chaque lot est un
# point de reprise, et la branche est poussée après chacun.
#
#   bash scripts/run_tier_a.sh            # 0,5B puis 1,5B
#   bash scripts/run_tier_a.sh qwen25-0.5b
set -u
cd "$(dirname "$0")/.." || exit 1

LANGS="eng_Latn fra_Latn arb_Arab spa_Latn hin_Deva"
REMOTE="https://${GH_TOKEN:-}@github.com/SAMAWELJABALLI/research-os.git"
mkdir -p results/logs

sync_and_push() {
    git add -A results LEDGER.jsonl 2>/dev/null
    git -c user.name=openhands -c user.email=openhands@all-hands.dev \
        commit -q -m "runs/tier-a: $1" 2>/dev/null
    if [ -n "${GH_TOKEN:-}" ]; then
        if git push -q "$REMOTE" HEAD:runs/tier-a 2>/tmp/push.err; then
            echo "[push] ok"
        else
            echo "[push] ÉCHEC : $(tail -1 /tmp/push.err)" | tee -a results/logs/push_failures.log
        fi
    fi
}

run_model() {
    local id=$1 short=$2
    for lang in $LANGS; do
        local start dur code status
        start=$(date +%s)
        echo "=== $short / $lang ==="
        uv run --extra transformers python src/inference/run.py \
            --model_id "$id" --model_short "$short" --task main \
            --n_items 400 --subset retained --langs "$lang" \
            --dtype float32 --backend transformers --device cpu --threads 4 \
            --batch_size "${BATCH:-8}" \
            > "results/logs/run__${short}__${lang}.log" 2>&1
        code=$?
        dur=$(( $(date +%s) - start ))
        status=ok; [ $code -ne 0 ] && status=failed
        python scripts/ledger.py --model_id "$id" --model_short "$short" \
            --langs "$lang" --status "$status" --exit_code "$code" --duration_s "$dur"
        sync_and_push "$short $lang ($status, ${dur}s)"
        [ $code -ne 0 ] && return 1
    done
    return 0
}

case "${1:-all}" in
    qwen25-0.5b) run_model Qwen/Qwen2.5-0.5B-Instruct qwen25-0.5b ;;
    qwen25-1.5b) run_model Qwen/Qwen2.5-1.5B-Instruct qwen25-1.5b ;;
    all)
        run_model Qwen/Qwen2.5-0.5B-Instruct qwen25-0.5b || { echo "0,5B échoué"; exit 1; }
        run_model Qwen/Qwen2.5-1.5B-Instruct qwen25-1.5b || { echo "1,5B échoué"; exit 1; }
        ;;
    *) echo "usage: $0 [all|qwen25-0.5b|qwen25-1.5b]"; exit 2 ;;
esac
echo "TERMINÉ"
