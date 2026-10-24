#!/bin/bash
#BSUB -J weight_ortho_9b
#BSUB -o logs/weight_ortho_9b_%J.out
#BSUB -e logs/weight_ortho_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 10:00                      # 10h wall time
#
# Unembedding Weight Orthogonalisation
#
# Projects SAE decoder directions for features 13151 and 10858 out of W_U
# and measures whether FPR changes.
#
# Four conditions (one model load):
#   baseline     -- unmodified W_U
#   ortho_13151  -- d_13151 projected out
#   ortho_10858  -- d_10858 projected out
#   ortho_both   -- both projected out sequentially
#
# --limit 300: same N as steering run for comparable CI (±2.6 pp at p≈0.94).
# Estimated runtime: 4 conditions × 600 samples × ~8s/inference ≈ 5.3h;
# model is loaded once and W_U is patched in-place between conditions.
#
# To submit: bsub < jobs/weight_ortho_9b.sh

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
source venv/bin/activate

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set - gated model download may fail"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE=$HF_HOME/hub

echo "=========================================="
echo "Job $LSB_JOBID starting on $(hostname)"
echo "Start time: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "=========================================="

python src/weight_orthogonalization.py \
    --model    9b          \
    --features 13151 10858 \
    --limit    300         \
    --seed     42

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
