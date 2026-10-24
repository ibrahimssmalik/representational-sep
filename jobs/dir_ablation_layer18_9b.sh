#!/bin/bash
#BSUB -J dir_ablation_layer18_9b
#BSUB -o logs/dir_ablation_layer18_9b_%J.out
#BSUB -e logs/dir_ablation_layer18_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 10:00                      # 10h wall time
#
# Directional Ablation (layer 18) (Arditi et al.)
#
# Companion to sae_ablation_layer18_9b.sh. The SAE run removes f_j * W_dec[j]
# at layer 18 only; layers 19-41 could rebuild the feature. This run projects
# d_j out of the residual stream at layer 18 and out of every write into it in
# layers 19-41 (Gemma-2 post-norms output into the stream, so those writes are
# hooked). From layer 18 onward the stream has zero component along d_j.
# ablate_both removes span(d_13781, d_5780) (orthonormalised, not sequential).
#
# Four conditions (one model load):
#   baseline     -- no hooks
#   ablate_13781 -- d_13781 removed from layer 18 onward
#   ablate_5780  -- d_5780 removed from layer 18 onward
#   ablate_both  -- span(d_13781, d_5780) removed from layer 18 onward
#
# Check parse_error_rate in the summary: an FPR drop coinciding with broken
# JSON output is degradation, not mechanism.
#
# --limit 300 + --seed 42: identical sample set to layer-18 ortho and SAE-ablation.
# Estimated runtime: ~5.3h.
#
# To submit: bsub < jobs/dir_ablation_layer18_9b.sh
# Smoke test: LIMIT=5 RUN_ID=dir_ablation_smoke bsub -W 1:00 < jobs/dir_ablation_layer18_9b.sh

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
    --mode           directional \
    --limit          "${LIMIT:-300}" \
    --seed           42          \
    ${RUN_ID:+--run-id "$RUN_ID"}

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
