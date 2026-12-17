#!/usr/bin/env bash
#SBATCH --job-name=iot-iforest
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$IOT_PROJECT_DIR/.env/bin/python" scripts/train.py --kind cpu --index "$SLURM_ARRAY_TASK_ID" \
  --cache-root "$IOT_RUN_ROOT/cache" --output "$IOT_RUN_ROOT/runs"
