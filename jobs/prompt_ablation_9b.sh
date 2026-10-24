#!/bin/bash
#BSUB -J prompt_ablation_9b
#BSUB -o logs/prompt_ablation_9b_%J.out
#BSUB -e logs/prompt_ablation_9b_%J.err
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 10:00                      # 10h wall time
#
# Prompt Ablation: No-CWE prompt experiment
#
# Tests whether the CWE request in the prompt causes the high FPR on patched code.
#
# Submit once per prompt (independent; can run in parallel):
#   PROMPT=cwe   bsub < jobs/prompt_ablation_9b.sh
#   PROMPT=nocwe bsub < jobs/prompt_ablation_9b.sh
#
# cwe   -- original CWE-Bench template (baseline prompt)
# nocwe -- same template minus the CWE-1000 instruction and cwe_class field
#
# Both runs record layer-38 SAE activations (features 13151, 10858) at the
# final prompt token, to test whether the CWE token drives them.
#
# Default: full population (903 V + 948 P, ~2.3h at ~4.5s/sample).
# SUBSET=300 gives the same 300V+300P as steering/weight_ortho.
# Smoke test: PROMPT=nocwe SUBSET=5 RUN_ID=m2_smoke bsub -W 1:00 < jobs/prompt_ablation_9b.sh

set -euo pipefail

: "${PROMPT:?set PROMPT=cwe or PROMPT=nocwe}"

cd "$(dirname "$0")/.."
mkdir -p logs
source venv/bin/activate

if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN not set - gated model download may fail"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_CACHE=$HF_HOME/hub

# Model + layer-38 SAE are already fully cached locally - force offline mode
# so from_pretrained() doesn't hit HF Hub for revalidation (avoids the
# unauthenticated-rate-limit retry loop seen on job 183895).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

echo "=========================================="
echo "Job $LSB_JOBID starting on $(hostname)"
echo "Start time: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'nvidia-smi unavailable')"
echo "=========================================="

python src/prompt_ablation.py \
    --prompt "$PROMPT" \
    --seed   42 \
    ${SUBSET:+--subset "$SUBSET"} \
    ${RUN_ID:+--run-id "$RUN_ID"}

echo "=========================================="
echo "Done at $(date)"
echo "=========================================="
