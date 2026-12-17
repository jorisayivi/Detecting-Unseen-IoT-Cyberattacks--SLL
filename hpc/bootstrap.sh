#!/usr/bin/env bash
# Run from a Ruche login shell: bash hpc/bootstrap.sh
set -euo pipefail

if ! type module >/dev/null 2>&1; then
    printf '%s\n' 'The module command is unavailable. Run this script from your Ruche login shell.' >&2
    exit 1
fi
if [[ -z "${WORKDIR:-}" ]]; then
    printf '%s\n' 'WORKDIR is not set. Inspect printenv WORKDIR before choosing the project storage location.' >&2
    exit 1
fi

IOT_CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export IOT_PROJECT_DIR="${IOT_PROJECT_DIR:-$WORKDIR/unseen-iot-ids}"
mkdir -p -- "$IOT_PROJECT_DIR" "$IOT_PROJECT_DIR/data/raw" "$IOT_PROJECT_DIR/data/processed" \
    "$IOT_PROJECT_DIR/runs" "$IOT_PROJECT_DIR/logs" "$IOT_PROJECT_DIR/artifacts" \
    "$IOT_PROJECT_DIR/.conda-pkgs" "$IOT_PROJECT_DIR/.pip-cache"
export CONDA_PKGS_DIRS="$IOT_PROJECT_DIR/.conda-pkgs"
export PIP_CACHE_DIR="$IOT_PROJECT_DIR/.pip-cache"

module purge
module load miniconda3/25.5.1/none-none
source "$(conda info --base)/etc/profile.d/conda.sh"
if [[ ! -f "$IOT_PROJECT_DIR/.env/conda-meta/history" ]]; then
    conda create --yes --prefix "$IOT_PROJECT_DIR/.env" --override-channels --channel conda-forge python=3.11 pip
fi
conda activate "$IOT_PROJECT_DIR/.env"
python -c 'import sys; assert sys.version_info[:2] == (3, 11), "Expected project Python 3.11"'
python -m pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cu118
python -m pip install --requirement "$IOT_CODE_DIR/requirements-common.txt"
python -m pip check
python -m pip freeze > "$IOT_PROJECT_DIR/artifacts/requirements-resolved.txt"
conda env export --prefix "$IOT_PROJECT_DIR/.env" > "$IOT_PROJECT_DIR/artifacts/environment-resolved.yml"
printf 'Project data/environment directory: %s\n' "$IOT_PROJECT_DIR"
printf 'Activate in a new shell with:\nmodule load miniconda3/25.5.1/none-none\nsource "$(conda info --base)/etc/profile.d/conda.sh"\nconda activate "%s/.env"\n' "$IOT_PROJECT_DIR"
