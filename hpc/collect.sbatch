#!/usr/bin/env bash
#SBATCH --job-name=iot-collect
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
cd -- "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
"$IOT_PROJECT_DIR/.env/bin/python" scripts/collect_results.py \
  --runs "$IOT_RUN_ROOT/runs" --output "$IOT_RUN_ROOT/results"
