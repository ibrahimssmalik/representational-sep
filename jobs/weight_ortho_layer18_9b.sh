#!/bin/bash
#BSUB -J weight_ortho_layer18_9b
#BSUB -o logs/weight_ortho_layer18_9b_%J.out
#BSUB -e logs/weight_ortho_layer18_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 10:00                      # 10h wall time
#
# Unembedding Weight Orthogonalisation (layer 18)
#
# Same design as weight_ortho_9b.sh, using layer-18 features 13781 and 5780.
# Feature IDs don't carry across SAE layers (each GemmaScope SAE is independent).
#
# Motivation: the layer-38 run (ortho_9b_20260807_093627) was a null result.
# Probe AUROC peaks at layer 18; the layer-18 steering run (9b_layer18_20260813_91100)
# showed a real effect. This tests whether the W_U null result was layer-specific.
#
# Four conditions (one model load):
#   baseline    -- unmodified W_U
#   ortho_13781 -- d_13781 projected out
#   ortho_5780  -- d_5780 projected out
#   ortho_both  -- both projected out sequentially
#
# --limit 300: same N as layer-38 run for comparable CI.
# Estimated runtime: 4 conditions x 600 samples x ~8s/inference ~= 5.3h;
# model is loaded once and W_U is patched in-place between conditions.
#
# To submit: bsub < jobs/weight_ortho_layer18_9b.sh

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
source venv/bin/activate

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set - gated model download may fail"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE=$HF_HOME/hub

# Model + layer-18 SAE are already fully cached locally - force offline mode
# so from_pretrained() doesn't hit HF Hub for revalidation. Job 183895 got
# stuck in a slow unauthenticated-rate-limit retry loop (18s CPU time over
# 68min wall clock) without this.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=========================================="
echo "Job $LSB_JOBID starting on $(hostname)"
echo "Start time: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "=========================================="

python src/weight_orthogonalization.py \
    --model          9b          \
    --features       13781 5780  \
    --layer-override 18          \
    --limit          300         \
    --seed           42

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
