#!/bin/bash
#BSUB -J dm_ablation_layer18_9b
#BSUB -o logs/dm_ablation_layer18_9b_%J.out
#BSUB -e logs/dm_ablation_layer18_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 10:00                      # 10h wall time
#
# Difference-of-Means Direction Ablation (layer 18)
#
# Follow-up to the SAE-feature ablations. Those features are nearly orthogonal
# to the V-vs-P difference-of-means direction (cos 0.04-0.09), so they cannot
# test whether the V/P distinction itself is used. Removing the
# difference-of-means direction equalises the V and P class means, which makes
# the classes linearly inseparable (Belrose et al., 2023).
#
# Directions come from scripts/compute_dm_directions.py (run it first), fitted
# on all V/P samples EXCEPT the 300V+300P evaluated here.
#
# Three conditions (one model load):
#   baseline      -- no hooks
#   dm_L18        -- layer-18 direction removed from layer 18 onward
#                    (layer-18 output + every post-norm write in layers 19-41)
#   dm_layerwise  -- each layer's own direction projected out of its output,
#                    every layer 18-41
#
# --record-layers saves post-ablation final-token residuals per condition;
# scripts/analyze_dm_ablation.py uses them to check whether V/P information
# is erased or rebuilt.
#
# --limit 300 + --seed 42: identical sample set to the other ablation runs.
# Estimated runtime: ~2.3h.
#
# To submit: bsub < jobs/dm_ablation_layer18_9b.sh
# Smoke test: LIMIT=5 RUN_ID=dm_ablation_smoke bsub -W 1:00 < jobs/dm_ablation_layer18_9b.sh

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
# so from_pretrained() doesn't hit HF Hub for revalidation (avoids the
# unauthenticated-rate-limit retry loop seen on job 183895).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=========================================="
echo "Job $LSB_JOBID starting on $(hostname)"
echo "Start time: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "=========================================="

python src/sae_ablation.py \
    --model          9b          \
    --layer-override 18          \
    --mode           dm          \
    --direction-file results/sae_ablation/dm_directions_9b.npz \
    --record-layers  18 24 30 38 \
    --limit          "${LIMIT:-300}" \
    --seed           42          \
    ${RUN_ID:+--run-id "$RUN_ID"}

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
