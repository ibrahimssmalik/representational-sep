#!/bin/bash
#BSUB -J grad_attr_9b
#BSUB -o logs/grad_attr_9b_%J.out
#BSUB -e logs/grad_attr_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 4:00
#
# Gradient-based Token Attribution (layer 38)
#
# Runs at layer 38 (features 13151 and 10858) as a validation baseline:
# if layer-38 and layer-18 results agree on high BOS fraction, the
# attribution method is calibrated and results are comparable across layers.
#
# --n-per-class 100: 100 V + 100 P = 200 samples; ~30 min at ~5-10s/sample.
#
# To submit: bsub < jobs/grad_attr_9b.sh

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs
source venv/bin/activate

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set - gated model download may fail"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE=$HF_HOME/hub

# Model + layer-38 SAEs are already fully cached locally - force offline mode
# so from_pretrained() doesn't hit HF Hub for revalidation (avoids the
# unauthenticated-rate-limit retry loop seen on job 183895).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=========================================="
echo "Job $LSB_JOBID starting on $(hostname)"
echo "Start time: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "=========================================="

python src/gradient_attribution.py \
    --model          9b           \
    --features       13151 10858  \
    --layer-override 38           \
    --n-per-class    100          \
    --min-count      5            \
    --top-k          50           \
    --seed           42

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
