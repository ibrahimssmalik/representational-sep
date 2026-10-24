#!/bin/bash
#BSUB -J probe_9b
#BSUB -o logs/probe_9b_%J.out
#BSUB -e logs/probe_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 4:00
#
# Layer-wise Linear Probe AUROC
#
# Hooks all 42 layers simultaneously; single forward pass per sample.
# Fits LogisticRegression + StratifiedKFold(5) at each layer for two contrasts:
#   vc: V vs. C
#   vp: V vs. P
#
# --n-per-class 100: 100 V + 100 P + all ~22 C = ~222 passes; ~1h total.
#
# To submit: bsub < jobs/probe_9b.sh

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

python src/linear_probe.py \
    --model       9b  \
    --n-per-class 100 \
    --n-folds     5   \
    --seed        42

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
