#!/bin/bash
#BSUB -J sae_decomposition_9b
#BSUB -o logs/sae_decomposition_9b_%J.out
#BSUB -e logs/sae_decomposition_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 8:00
#
# SAE Feature Decomposition (all 42 layers, 9B model)
#
# --pile-samples 500: matches the experiment reported in the paper.
#
# After this completes, src/extract_features.py --layer 18 produces the
# V-vs-P feature ranking at the probe peak layer (Section 5.2).
#
# To submit: bsub < jobs/sae_decomposition_9b.sh
# Smoke test: python src/sae_decomposition.py --model 9b --pile-samples 5

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
source venv/bin/activate

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set - gated model download may fail"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE=$HF_HOME/hub
# NOTE: do NOT set HF_HUB_OFFLINE here. sae_decomposition downloads GemmaScope SAEs
# for all 42 layers on first run; downstream jobs that assume the cache is warm can
# then set OFFLINE safely.

echo "=========================================="
echo "Job $LSB_JOBID starting on $(hostname)"
echo "Start time: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "=========================================="

python src/sae_decomposition.py \
    --model        9b  \
    --pile-samples 500

python src/extract_features.py \
    --model 9b \
    --layer 18 \
    --top-k 30

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
