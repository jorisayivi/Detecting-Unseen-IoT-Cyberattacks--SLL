#!/usr/bin/env bash
#SBATCH --job-name=iot-neural
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$IOT_PROJECT_DIR/.env/bin/python" scripts/train.py --kind gpu --index "$SLURM_ARRAY_TASK_ID" \
  --cache-root "$IOT_RUN_ROOT/cache" --output "$IOT_RUN_ROOT/runs" \
  --pretrain-epochs "${IOT_PRETRAIN_EPOCHS:-30}" --finetune-epochs "${IOT_FINETUNE_EPOCHS:-60}" \
  --batch-size "${IOT_BATCH_SIZE:-4096}"
