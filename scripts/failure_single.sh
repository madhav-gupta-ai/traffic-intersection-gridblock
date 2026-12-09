#!/bin/bash
#SBATCH --job-name=failure
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/failure_%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

SEED="$1"
METHOD="$2"

ROOT="outputs/tabular_two_lane_5/pretraining_100000/posttraining"
OUT="$ROOT/seed_${SEED}/failure/$METHOD"

if [ -f "$OUT/metrics.json" ]; then
    echo "SKIP: seed=$SEED method=$METHOD"
    exit 0
fi

if [ -d "$OUT" ]; then
    mv "$OUT" "${OUT}.backup_${SLURM_JOB_ID}"
fi

echo "START: seed=$SEED method=$METHOD"

python -u -m src.run_tabular_comparison \
    --mechanism failure \
    --method "$METHOD" \
    --seed "$SEED"

echo "DONE: seed=$SEED method=$METHOD"
