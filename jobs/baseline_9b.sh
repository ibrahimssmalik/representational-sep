#!/bin/bash
#BSUB -J baseline_9b
#BSUB -o logs/baseline_9b_%J.out
#BSUB -e logs/baseline_9b_%J.err
#BSUB -n 4
#BSUB -R "rusage[mem=48000]"        # 48 GB RAM; 9B model needs ~18 GB GPU + host overhead
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -q normal
#BSUB -W 12:00                      # 12h wall time

cd "$(dirname "$0")/.."
mkdir -p logs
source venv/bin/activate

echo "Job $LSB_JOBID starting on $(hostname) at $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

python src/baseline_inference.py --model 9b

echo "Done at $(date)"
