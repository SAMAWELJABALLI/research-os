#!/bin/bash
# Palier B : 7,6B en fp32 sur A100 80 Go (§6.5).
#
# À vérifier sur la documentation IDRIS avant soumission : le nom de la partition
# 80 Go et la contrainte associée évoluent. `--constraint=a100_80gb` sélectionne
# les cartes de 80 Go sur la partition A100 80 Go ; `--account` doit porter
# l'allocation @a100 du projet, sans quoi le job est rejeté à la soumission.
#
#SBATCH --job-name=linguafide-8b-fp32
#SBATCH --partition=gpu_p5
#SBATCH --constraint=a100_80gb
#SBATCH --account=CHANGER@a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/slurm_%j.out
#SBATCH --error=results/logs/slurm_%j.err

set -u
cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p results/logs

MODEL_ID=${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}
MODEL_SHORT=${MODEL_SHORT:-qwen25-7b}
LANGS=${LANGS:-eng_Latn,fra_Latn,arb_Arab,spa_Latn,hin_Deva}

module purge
module load pytorch-gpu/pyTorch/2.1.2

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HF_HOME=${HF_HOME:-$WORK/.cache/huggingface}

START=$(date +%s)

# Le journal est écrit même si le run échoue : c'est son intérêt.
record() {
    local code=$1 status=$2
    python scripts/ledger.py --model_id "$MODEL_ID" --model_short "$MODEL_SHORT" \
        --langs "$LANGS" --status "$status" --exit_code "$code" \
        --duration_s $(( $(date +%s) - START )) --backend transformers \
        --device cuda --dtype float32 \
        --note "jean-zay ${SLURM_JOB_ID:-local} ${SLURM_JOB_PARTITION:-?} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
}
trap 'record 143 failed' TERM INT

python src/inference/run.py \
    --model_id "$MODEL_ID" --model_short "$MODEL_SHORT" --task main \
    --n_items 400 --subset retained --langs "$LANGS" \
    --dtype float32 --backend transformers --device cuda --threads "$SLURM_CPUS_PER_TASK"
CODE=$?
record $CODE $([ $CODE -eq 0 ] && echo ok || echo failed)

# TF32 resterait invisible sans ce contrôle : il ne change pas les tenseurs, il
# change ce qu'ils contiennent. Le runner lève si la précision n'est pas "highest".
grep -q "TF32" results/logs/slurm_${SLURM_JOB_ID}.err 2>/dev/null && echo "ALERTE TF32" >&2
exit $CODE
