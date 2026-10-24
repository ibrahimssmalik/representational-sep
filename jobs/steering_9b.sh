#!/bin/bash
#BSUB -J steering_9b
#BSUB -o logs/steering_9b_%J.out
#BSUB -e logs/steering_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 48:00
#
# Activation Steering Sweep
#
# --limit 300  : 300 samples per group (~28h at 8 s/inference)
# --n-alpha 21 : 21 evenly-spaced alpha values (step 20)
# Results: results/interventions/{run_id}/
# To submit: bsub < jobs/steering_9b.sh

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

RUN_ID="9b_full_$(date +%Y%m%d)_${LSB_JOBID:-local}"

python src/activation_steering.py \
    --model      9b          \
    --features   13151 10858 \
    --limit      300         \
    --n-alpha    21          \
    --alpha-max  200         \
    --seed       42          \
    --run-id     "$RUN_ID"

echo "=========================================="
echo "Done at $(date)"
echo "Results: results/interventions/$RUN_ID/"
echo "=========================================="
