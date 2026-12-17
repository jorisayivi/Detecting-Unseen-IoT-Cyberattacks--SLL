#!/usr/bin/env bash
#SBATCH --job-name=iot-cache
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$IOT_PROJECT_DIR/.env/bin/python" scripts/build_caches.py \
  --prepared "$IOT_PREPARED_DIR" --output "$IOT_RUN_ROOT/cache" --max-train "${IOT_TRAIN_CAP:-2000000}"
