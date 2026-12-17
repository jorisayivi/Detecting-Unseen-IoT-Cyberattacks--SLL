# Kaggle notebook entry points

The [CLI workflow](KAGGLE_CLI.md) is the preferred way to manage jobs locally. These notebooks provide the same execution path through Kaggle's editor. Each includes verified source from a fixed commit, so a private GitHub repository does not require a token in the notebook.

| Notebook | Hardware | Purpose |
|---|---|---|
| `01_prepare_data.ipynb` | CPU | Download/audit/deduplicate the pinned corpus; already completed, use its saved output |
| `02_train_gpu.ipynb` | GPU T4 x2 | One main or ablation holdout/seed chunk |
| `03_isolation_forest_cpu.ipynb` | CPU | Three Isolation Forest seeds for one holdout |
| `04_collect_results.ipynb` | CPU | Combine completed saved outputs and make result tables/plots |

## Start a new agreed training chunk

1. Import `02_train_gpu.ipynb` through File, Import Notebook, Upload.
2. Add the verified preparation output `redaabid/iot-prepare-cli/1` through Add Input. Obtain private view access first if you are a collaborator.
3. Enable GPU T4 x2 and Internet. Run diagnostics/setup/input checks and tests.
4. Set the agreed holdout, seed and study. Keep MAX_TRAIN at 2,000,000 and EVAL_CAP at zero unless a changed population is explicitly declared.
5. Choose Save Version, Save & Run All for a background execution with saved output.
6. Inspect actual completion, pilot, failures and saved metric files. A main chunk expects nine neural fits; an ablation chunk expects five.

Use separate notebook IDs for independent chunks. Stop unused interactive GPU sessions. Queues, quotas, actual throughput and early stopping determine completion time. The entire 105-fit study is not one notebook run.

If an experiment was run interactively, Quick Save must explicitly save its output files. Verify required files in the saved version instead of relying on printed cell output. A newer version can contain no output even when an older one did. The verified shared prepared version above includes the full feature matrix.

For interrupted jobs, follow the source-pin/resume rules in [project context](PROJECT_CONTEXT.md). Read [the experiment plan](OVERNIGHT.md) for populations, controls and result interpretation. Official platform documentation: [Kaggle notebooks](https://www.kaggle.com/docs/notebooks).
