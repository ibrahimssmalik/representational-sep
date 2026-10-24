#!/bin/bash
#BSUB -J steering_layer18_9b
#BSUB -o logs/steering_layer18_9b_%J.out
#BSUB -e logs/steering_layer18_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 48:00
#
# Activation Steering Sweep (layer 18)
#
# Features 13781 and 5780: top V-vs-P discriminators at layer 18
# (diff +0.230 and +0.204; see results/sae_decomp/9b_20260728_140250/vp_features_layer18.json).
# Feature IDs don't carry across SAE layers; 13781/5780 are layer-18-native.
#
# Motivation: probe AUROC peaks at layer 18 and declines by layer 38.
# The layer-38 weight orthogonalisation was a null result; this tests whether
# intervening at the probe peak layer changes that picture.
#
# --limit 300  : same N as layer-38 run for a directly comparable CI
# --n-alpha 21 : 21 evenly-spaced alpha values (step 20)
# Observed runtime for the layer-38 sweep was ~35h; same budget here.
# Results: results/steering_layer18/{run_id}/
# To submit: bsub < jobs/steering_layer18_9b.sh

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

RUN_ID="9b_layer18_$(date +%Y%m%d)_${LSB_JOBID:-local}"

python src/activation_steering.py \
    --model          9b          \
    --features       13781 5780  \
    --layer-override 18          \
    --limit          300         \
    --n-alpha        21          \
    --alpha-max      200         \
    --seed           42          \
    --run-id         "$RUN_ID"

echo "=========================================="
echo "Done at $(date)"
echo "Results: results/steering_layer18/$RUN_ID/"
echo "=========================================="
