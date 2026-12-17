# Run Kaggle jobs from a local terminal

The official `kaggle` package can submit the existing notebooks, check saved output files, stream logs and retrieve results. Source editing stays local; training runs on Kaggle. This uses queued, versioned jobs rather than an interactive SSH shell. Quotas and runtime limits still apply.

Install the CLI in a separate environment, then sign in using `kaggle auth login`. The browser login is a one-time step; do not put API tokens into notebooks or the repository. On Windows, from the repository root:

```powershell
python -m venv .tools/kaggle-cli
& .\.tools\kaggle-cli\Scripts\python.exe -m pip install -r requirements-kaggle-cli.txt
& .\.tools\kaggle-cli\Scripts\kaggle.exe auth login
```

For the remaining examples, use that executable's full path if `kaggle` is not on PATH. The explicit `six` dependency fixes an undeclared dependency in the current CLI's upload helper when installed in a fresh environment.

Before training, inspect the already prepared output:

```powershell
kaggle kernels status redaabid/iot-prepare-ciciot2023-full
kaggle kernels files redaabid/iot-prepare-ciciot2023-full --page-size 200
```

Only use that source if the saved output includes the completed `prepared_v1` arrays and `_SUCCESS`. The CLI cannot recover unsaved files from an existing browser draft. If the saved output is empty, preserve the active draft and save its output through the browser; otherwise a fresh CPU preparation job can rebuild it.

Generate the full experiment matrix without submitting jobs:

```powershell
python tools/build_kaggle_jobs.py --username redaabid --prepared-source redaabid/iot-prepare-ciciot2023-full
```

The generator creates 17 private job folders: one optional CPU preparation, nine main GPU chunks, three ablation GPU chunks, three CPU baseline jobs and a final collector. It keeps the original methods, seeds, label budgets and training/test population caps. The main chunks each contain nine neural fits; the whole study still contains 105 evaluated fits.

Submit the first main chunk only after confirming its prepared input exists:

```powershell
kaggle kernels push -p artifacts/kaggle_jobs/iot-main-recon-s17 --accelerator NvidiaTeslaT4 --timeout 39600
kaggle kernels status redaabid/iot-main-recon-s17
kaggle kernels logs redaabid/iot-main-recon-s17
```

Inspect actual allocation and first-run timings before launching more GPU jobs. Metadata requests GPU T4 x2; the notebook checks the actual devices. The final collector needs the final saved outputs from the training jobs before submission. Separate folders keep code and metadata for each run together; pushing a folder launches its run.

For an automatic handoff from an already submitted CPU preparation to the first GPU chunk:

```powershell
& .\.tools\kaggle-cli\Scripts\python.exe tools/continue_kaggle_pipeline.py --prepared redaabid/iot-prepare-cli/1 --job artifacts/kaggle_jobs/iot-main-recon-s17 --state artifacts/kaggle_control/pipeline_state.json
```

This verifies all required saved arrays through small HTTP range requests, including the feature matrix's full byte length, without downloading the multi-gigabyte dataset to the laptop. It stops on incomplete data and records the GPU submission. Keep the local controller running with internet access until submission; after that the remote GPU job runs independently. Its state file and sanitized receipts contain no authentication tokens or signed download URLs.

Download only compact summaries initially, rather than the multi-gigabyte prepared dataset or prediction arrays:

```powershell
kaggle kernels output redaabid/iot-main-recon-s17 -p artifacts/kaggle_downloads/recon-s17 --file-pattern '.*(session_summary|completion)\.json$'
```

Official references: [installation and login](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md), [job commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [input and GPU metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
