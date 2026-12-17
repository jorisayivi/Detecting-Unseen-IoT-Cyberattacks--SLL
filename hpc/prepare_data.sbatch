#!/usr/bin/env bash
# Submit from ~/project after uploading the updated scripts.
#SBATCH --job-name=iot-prepare
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=iot-prepare-%j.log
set -euo pipefail

: "${WORKDIR:?WORKDIR is not set}"
IOT_PROJECT_DIR="${IOT_PROJECT_DIR:-$WORKDIR/unseen-iot-ids}"
IOT_PREPARED_DIR="${IOT_PREPARED_DIR:-$IOT_PROJECT_DIR/data/processed/prepared_v1}"
cd -- "${SLURM_SUBMIT_DIR:?Submit this job from the project code directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
"$IOT_PROJECT_DIR/.env/bin/python" scripts/prepare_data.py \
    --data "$IOT_PROJECT_DIR/data/raw/ciciot2023" \
    --output "$IOT_PREPARED_DIR"
