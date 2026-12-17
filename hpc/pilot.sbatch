#!/usr/bin/env bash
#SBATCH --job-name=iot-pilot
#SBATCH --partition=gpu_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$IOT_PROJECT_DIR/.env/bin/python" -m unittest discover -s tests -v
"$IOT_PROJECT_DIR/.env/bin/python" scripts/train.py --kind pilot \
  --cache-root "$IOT_RUN_ROOT/cache" --output "$IOT_RUN_ROOT/runs"
