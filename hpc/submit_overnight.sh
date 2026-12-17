#!/usr/bin/env bash
# Usage: bash hpc/submit_overnight.sh --prepare-job 3108713
# Submits work; never cancels existing jobs or overwrites source data.
set -euo pipefail
SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PREPARE_JOB=""
while (($#)); do
  case "$1" in
    --prepare-job) PREPARE_JOB="${2:?Missing preparation job ID}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
: "${WORKDIR:?WORKDIR is not set}"
export IOT_PROJECT_DIR="${IOT_PROJECT_DIR:-$WORKDIR/unseen-iot-ids}"
export IOT_PREPARED_DIR="${IOT_PREPARED_DIR:-$IOT_PROJECT_DIR/data/processed/prepared_v1}"
export IOT_RUN_ROOT="${IOT_RUN_ROOT:-$IOT_PROJECT_DIR/artifacts/study_v1}"
GPU_PARALLEL="${IOT_GPU_PARALLEL:-4}"
CPU_PARALLEL="${IOT_CPU_PARALLEL:-3}"
[[ "$GPU_PARALLEL" =~ ^[1-9][0-9]*$ && "$CPU_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'Concurrency must be positive integers.' >&2; exit 2; }
if [[ -e "$IOT_RUN_ROOT/submission.env" || -d "$IOT_RUN_ROOT/code" ]]; then
  echo "Run root already submitted or initialized: $IOT_RUN_ROOT. Use a new IOT_RUN_ROOT for another study." >&2
  exit 2
fi
if [[ -f "$IOT_PREPARED_DIR/_SUCCESS" ]]; then
  PREP_DEP=()
else
  [[ "$PREPARE_JOB" =~ ^[0-9]+$ ]] || { echo 'Provide the running preparation ID with --prepare-job.' >&2; exit 2; }
  PREP_DEP=("--dependency=afterok:$PREPARE_JOB")
fi
mkdir -p -- "$IOT_RUN_ROOT/logs" "$IOT_RUN_ROOT/code"
cp -a -- "$SOURCE_DIR/." "$IOT_RUN_ROOT/code/"
cd -- "$IOT_RUN_ROOT/code"
PYTHON="$IOT_PROJECT_DIR/.env/bin/python"
"$PYTHON" scripts/make_overnight_plan.py
"$PYTHON" -m pip freeze > "$IOT_RUN_ROOT/package_versions.txt"
COMMON=(--chdir="$IOT_RUN_ROOT/code" --export=ALL)
CACHE_JOB=$(sbatch --parsable "${COMMON[@]}" "${PREP_DEP[@]}" --output="$IOT_RUN_ROOT/logs/cache-%j.log" hpc/cache.sbatch)
printf 'CACHE_JOB=%s\n' "$CACHE_JOB" > "$IOT_RUN_ROOT/submission.env"
PILOT_JOB=$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$CACHE_JOB" --output="$IOT_RUN_ROOT/logs/pilot-%j.log" hpc/pilot.sbatch)
printf 'PILOT_JOB=%s\n' "$PILOT_JOB" >> "$IOT_RUN_ROOT/submission.env"
GPU_JOB=$(sbatch --parsable "${COMMON[@]}" --partition="${IOT_GPU_PARTITION:-gpu}" \
  --dependency="afterok:$PILOT_JOB" --array="0-59%$GPU_PARALLEL" \
  --output="$IOT_RUN_ROOT/logs/neural-%A_%a.log" hpc/train_array.sbatch)
printf 'GPU_JOB=%s\n' "$GPU_JOB" >> "$IOT_RUN_ROOT/submission.env"
CPU_JOB=$(sbatch --parsable "${COMMON[@]}" --dependency="afterok:$CACHE_JOB" --array="0-8%$CPU_PARALLEL" \
  --output="$IOT_RUN_ROOT/logs/iforest-%A_%a.log" hpc/iforest_array.sbatch)
printf 'CPU_JOB=%s\n' "$CPU_JOB" >> "$IOT_RUN_ROOT/submission.env"
COLLECT_JOB=$(sbatch --parsable "${COMMON[@]}" --dependency="afterany:$GPU_JOB:$CPU_JOB" \
  --output="$IOT_RUN_ROOT/logs/collect-%j.log" hpc/collect.sbatch)
printf 'COLLECT_JOB=%s\n' "$COLLECT_JOB" >> "$IOT_RUN_ROOT/submission.env"
printf '\nSubmitted study in %s\n' "$IOT_RUN_ROOT"
cat "$IOT_RUN_ROOT/submission.env"
printf '\nCheck: squeue -u "$USER"\n'
printf 'Preparation/cache/pilot failures block dependent training. Review logs before leaving.\n'
