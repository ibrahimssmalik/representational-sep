#!/bin/bash
#BSUB -J attention_9b
#BSUB -o logs/attention_9b_%J.out
#BSUB -e logs/attention_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 12:00                      # 12h wall time
#
# Attention Head Analysis
#
# For each of 42x16 = 672 attention heads, measures attention from the final
# prompt token onto the Java code block across V/P/C classes.
#
# --n-per-class 100 : 100 V + 100 P + all ~22 C = 222 forward passes (~7.5h).
#
# To submit: bsub < jobs/attention_9b.sh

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

python src/attention_analysis.py \
    --model       9b  \
    --n-per-class 100 \
    --seed        42

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
