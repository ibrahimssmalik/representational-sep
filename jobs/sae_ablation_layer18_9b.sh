#!/bin/bash
#BSUB -J sae_ablation_layer18_9b
#BSUB -o logs/sae_ablation_layer18_9b_%J.out
#BSUB -e logs/sae_ablation_layer18_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 10:00                      # 10h wall time
#
# SAE Zero-Ablation (layer 18)
#
# Stronger replacement for W_U-only orthogonalisation (ortho_9b_20260817_120516).
# A forward hook at layer 18 subtracts f_j * W_dec[j] for each targeted feature
# at every position; all 23 downstream layers see the stream as if the feature
# had never fired.
#
# Four conditions (one model load):
#   baseline     -- no hook
#   ablate_13781 -- feature 13781 removed at layer 18
#   ablate_5780  -- feature 5780 removed at layer 18
#   ablate_both  -- both removed
#
# --limit 300 + --seed 42: identical sample set to the layer-18 ortho run.
# Estimated runtime: ~5.3h; the SAE encode per forward step is negligible.
#
# To submit: bsub < jobs/sae_ablation_layer18_9b.sh
# Smoke test: LIMIT=5 RUN_ID=sae_ablation_smoke bsub -W 1:00 < jobs/sae_ablation_layer18_9b.sh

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
    --features       13781 5780  \
    --layer-override 18          \
    --limit          "${LIMIT:-300}" \
    --seed           42          \
    ${RUN_ID:+--run-id "$RUN_ID"}

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
