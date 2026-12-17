#!/usr/bin/env bash
# Submit from the code directory: sbatch hpc/check_gpu.sbatch
#SBATCH --job-name=iot-gpu-check
#SBATCH --partition=gpu_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=iot-gpu-check-%j.log
set -euo pipefail

: "${WORKDIR:?WORKDIR is not set}"
IOT_PROJECT_DIR="${IOT_PROJECT_DIR:-$WORKDIR/unseen-iot-ids}"
cd -- "${SLURM_SUBMIT_DIR:?Submit this job from the project code directory}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$IOT_PROJECT_DIR/.env/bin/python" scripts/check_environment.py \
    --output "$IOT_PROJECT_DIR/artifacts/gpu-check-$SLURM_JOB_ID.json"
