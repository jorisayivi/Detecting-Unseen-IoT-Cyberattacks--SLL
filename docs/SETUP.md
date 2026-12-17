# Setup and execution

Use Python 3.11. The reference Ruche environment uses PyTorch 2.7.1 with CUDA 11.8. Raw data and generated files belong in a runtime directory outside the repository.

## Read and test locally

```bash
git clone https://github.com/jorisayivi/Detecting-Unseen-IoT-Cyberattacks--SLL.git
cd Detecting-Unseen-IoT-Cyberattacks--SLL
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-common.txt
python -m unittest discover -s tests -v
```

For Windows PowerShell, create the environment with `py -3.11 -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1`. The CPU install above is enough for the synthetic tests; use a CUDA build for GPU training.

The tests generate temporary synthetic data, including conflicting duplicate vectors and a completely reserved family. They do not need the real CSVs. They fit all five model paths on a small fixture and check saved outputs. Passing them does not establish real-data detection performance.

## Ruche environment

The first study is already submitted. See [RUN_STATUS.md](RUN_STATUS.md) before repeating any setup or submission.

For a new installation, clone the code into a small code directory on Ruche, then run:

```bash
bash hpc/bootstrap.sh
export IOT_PROJECT_DIR="${WORKDIR:?WORKDIR is not set}/unseen-iot-ids"
sbatch hpc/check_gpu.sbatch
```

Bootstrap uses the available `miniconda3/25.5.1/none-none` module, creates `$IOT_PROJECT_DIR/.env`, installs the CUDA 11.8 PyTorch wheel and records resolved packages. It does not modify shell startup files. On an existing shared runtime, coordinate with the group before changing packages.

## Acquire the pinned CSV corpus

```bash
"$IOT_PROJECT_DIR/.env/bin/python" scripts/download_data.py --output "$IOT_PROJECT_DIR/data/raw/ciciot2023" --workers 4
```

This downloads approximately 8.92 GB from the pinned mirror. The manifest records all 309 selected paths and their integrity identities. Verified existing files are skipped, partial downloads are not treated as completed files, and a receipt is written. Do not run two downloaders against the same output directory.

Run the bounded schema audit on a CPU allocation:

```bash
srun --partition=cpu_med --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:30:00 "$IOT_PROJECT_DIR/.env/bin/python" scripts/audit_csv.py --data "$IOT_PROJECT_DIR/data/raw/ciciot2023" --output "$IOT_PROJECT_DIR/artifacts/schema_audit.json"
```

It checks the first 2,000 rows per file. Its family counts are not population counts.

## Full preparation and training

If preparation has not already been run, submit it once:

```bash
sbatch hpc/prepare_data.sbatch
```

It reads the full corpus, counts records, deduplicates retained feature vectors, quarantines cross-family conflicts and creates fixed hash partitions. It requests eight CPU cores and 64 GB RAM. Output is `$IOT_PROJECT_DIR/data/processed/prepared_v1`; a nonempty output is not overwritten.

Once preparation has started, use its submitted job ID with the [overnight launcher](OVERNIGHT.md). If `_SUCCESS` already exists, the completed preparation is reused. The launcher builds three known-only holdout caches, runs a real-data GPU pilot and schedules the complete experiment matrix. Use a fresh `IOT_RUN_ROOT` for another study.

## Result collection

Collection is submitted automatically. To rerun it after checking jobs:

```bash
"$IOT_PROJECT_DIR/.env/bin/python" scripts/collect_results.py --runs "$IOT_PROJECT_DIR/artifacts/study_v1/runs" --output "$IOT_PROJECT_DIR/artifacts/study_v1/results"
```

Check `completion.json` first. The complete study has 105 fitted/evaluated models, plus 33 pretraining checkpoints. Pilot results are excluded. The collector writes per-run metrics, mean/sample-SD tables, label-efficiency plots, ablations and fixed-example ROC/PR curves.
