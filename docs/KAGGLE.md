# Kaggle migration: step by step

The account screenshot on 17 December shows **GPU T4 x2 available and 30 hours remaining**. Ruche access is unavailable following the security incident reported to the team. No Ruche results have been recovered or assumed completed.

The Kaggle migration keeps the same pinned CSV release, 37 features, hash partitions, train-only transforms, two-million-record training cap, full eligible test population, methods, budgets and seeds. It replaces Slurm orchestration with notebook sessions; it does not introduce a different dataset or headline method.

## 1. Start with the CPU preparation notebook

In the GPU confirmation popup, click **Cancel**. The first notebook prepares data and does not need a GPU.

1. Download [01_prepare_data.ipynb](../notebooks/01_prepare_data.ipynb).
2. In Kaggle, choose **File -> Import Notebook -> Upload** and select that notebook. Use notebook import, rather than the right-side Input Upload button.
3. Rename it `iot-prepare-ciciot2023`.
4. Set **Accelerator: None** and **Internet: On** in notebook/session settings.
5. Run the short diagnostic, code-download and test cells. They print environment and disk availability. If an import, test or capacity check fails, keep the error output for diagnosis. Do not replace Kaggle's GPU PyTorch installation with the Ruche bootstrap.
6. The long cell is labeled. Instead of first running it interactively, select **Save Version -> Save & Run All**. This runs the notebook from a clean session and saves the output when successful.
7. Wait for the version to finish. Its output should contain `prepared_v1/_SUCCESS`, `metadata.json`, `platform_manifest.json` and the prepared arrays.

The notebooks include a compressed copy of the tracked project source from a fixed commit and verify its SHA-256 before extraction. No GitHub login, token, code upload or repository visibility change is needed. Internet access is still required to download all 309 CSVs directly to Kaggle, about 8.92 GB. No dataset upload from the laptop is necessary. Raw CSVs and temporary ingestion arrays stay under `/kaggle/temp`; only final prepared arrays are saved under `/kaggle/working`.

If an older imported notebook fails with `could not read Username for 'https://github.com'`, import the current notebook through **File -> Import Notebook -> Upload**. That failure occurs before dataset preparation starts. The current notebooks load embedded code instead of cloning the private repository.

The full build checks for about 43 GB of temporary free disk. Saved prepared output is checked against an 18.5 GB safety budget. Kaggle documents a 20 GB saved-output allowance. If the temporary disk is smaller, stop at the capacity error and inspect the actual storage; do not silently switch datasets or truncate records.

**Saving matters:** the notebook's draft autosave is not evidence that the prepared arrays were preserved. Confirm that the saved version completed and its Output contains the files before stopping the session or moving to training.

## 2. Attach the prepared data to a GPU notebook

1. Import [02_train_gpu.ipynb](../notebooks/02_train_gpu.ipynb) into a new Kaggle notebook.
2. Rename it `iot-main-recon-s17`.
3. Use **Add Input -> Notebook Outputs**, find your completed preparation notebook, and attach that saved output. Depending on the UI, the notebook-output category may appear under Code/Notebooks. Grant collaborators access if the preparation notebook is private.
4. Set **GPU T4 x2** and **Internet On**. Accept the accelerator confirmation. Wait for allocation if Kaggle queues the session.
5. Run the diagnostic/bootstrap/input-validation cells. The diagnostic should show CUDA available and two T4 GPUs. The input check finds the prepared folder automatically and prints its measured record counts.
6. Keep the first configuration as supplied:

```python
HOLDOUT = "Recon"
SEED = 17
STUDY = "main"
MAX_TRAIN = 2_000_000
EVAL_CAP = 0
RESUME_RUNS = None
```

7. Choose **Save Version -> Save & Run All** for the long execution. A small real-data GPU pilot runs before the main fits. Logs are saved even when a model fails, and the session summary identifies incomplete fits.

One main chunk runs two SSL pretraining checkpoints and **nine neural fits**: the supervised, random-mask and group-mask models at 1%, 10% and 100% labels. Two separate processes use the two GPUs. The code does not pretend that two GPUs form a single shared 32 GB device.

The scheduler has a nine-hour budget to leave headroom below Kaggle's documented twelve-hour session limit. It also stops scheduling if saved files approach 17.5 GB. Actual queues and training speed remain unmeasured until the first real run.

## 3. Check the first chunk

Inspect the saved output and its `main_Recon_s17/session_summary.json`:

```json
{"status": "complete", "expected_fits": 9, "completed_fits": 9}
```

This is the intended completion shape, **not an already observed result**. Confirm the actual fields. If status is partial, inspect `missing`, `exits` and the logs. The small pilot lives in `runs/pilot` and is not counted in study metrics.

The per-chunk `results/completion.json` describes progress against all 105 study fits. Missing fits from other notebooks are expected at this stage. Use `session_summary.json` to judge the individual chunk.

Read the first real timing and memory measurements before deciding how many sessions to run concurrently. A notebook can be queued even with quota remaining. Stop unused interactive GPU sessions so they do not consume the allowance.

## 4. Complete the main matrix

Create a separate copy of the GPU notebook for each holdout/seed pair, changing only the configuration and notebook name:

| Notebook name | HOLDOUT | SEED | Expected fits |
|---|---|---:|---:|
| iot-main-recon-s17 | Recon | 17 | 9 |
| iot-main-web-s17 | Web | 17 | 9 |
| iot-main-mirai-s17 | Mirai | 17 | 9 |
| iot-main-recon-s29 | Recon | 29 | 9 |
| iot-main-web-s29 | Web | 29 | 9 |
| iot-main-mirai-s29 | Mirai | 29 | 9 |
| iot-main-recon-s43 | Recon | 43 | 9 |
| iot-main-web-s43 | Web | 43 | 9 |
| iot-main-mirai-s43 | Mirai | 43 | 9 |

Together these are the 81 main neural fits and 18 pretraining checkpoints. Each session uses the same saved preparation version and fixed training cap. Dataset transformations are still fitted separately using only the eligible known training pool for each holdout.

Independent copies keep each output identifiable for later aggregation. Do not change a notebook's settings mid-run. Team members can run assigned chunks through their own legitimate accounts and share their outputs; coordinate to avoid duplicate work.

## 5. Run originality ablations

Use three new GPU notebook copies. Set `HOLDOUT = "Recon"`, `STUDY = "ablations"`, and use seeds 17, 29 and 43 separately. Each copy expects **five neural fits**, all at 10% labels:

- Random-feature masking at 15% and 50%.
- Traffic-group masking at 15% and 50%.
- Shuffled groups at 30%, preserving group sizes.

The main matrix supplies the 30% random/group controls. Combined, the extensions add 15 pretraining checkpoints and 15 fits. The complete neural study remains 33 pretrains and 96 fits. One/three prototypes, softmax and fixed-temperature energy are evaluated from each neural fit.

## 6. Run Isolation Forest without a GPU

Import [03_isolation_forest_cpu.ipynb](../notebooks/03_isolation_forest_cpu.ipynb). Set **Accelerator None; Internet On**, attach the prepared output and choose the holdout.

Make three copies, one for Recon, one for Web and one for Mirai. Each runs all three seeds, producing the nine baseline fits. These CPU sessions do not require GPU allocation.

## 7. Continue an interrupted chunk

1. Preserve the saved incomplete notebook output.
2. In a new copy with identical holdout, seed, study and model settings, attach both preparation and the prior output.
3. Set `RESUME_RUNS` to the prior output's `runs` directory under `/kaggle/input`.
4. Run the new version. Completed stages are reused after code/config/cache checks. An interrupted stage restarts; optimizer/random-generator state is not resumed mid-epoch.
5. Use the final continuation output for aggregation. Avoid attaching conflicting independent reruns of the same fit.

The saved output includes full test predictions, checkpoints, histories, calibrations, a small embedding sample, cache lineage and package versions. Large transformed feature caches are temporary and rebuilt from the same prepared data when needed.

## 8. Merge and download the results

Import [04_collect_results.ipynb](../notebooks/04_collect_results.ipynb) with **Accelerator None; Internet On**. Attach all final training/ablation/baseline outputs. Run and save it.

The merger links input directories in temporary storage rather than copying all prediction arrays into saved output. It rejects different cache populations and conflicting duplicates. Identical duplicate fits are counted once. Pilots and synthetic orchestration tests are excluded.

Download `final_results/`. Check `completion.json`: the complete study expects **105 fitted/evaluated models**. Use the actual counts; report any missing methods/seeds. The folder includes CSVs, aggregates, label-efficiency plots, ablations and fixed-example ROC/PR curves.

## Reproducibility and sources

The supplied notebooks pin a code commit. Preparation also records the actual code revision, immutable dataset revision, receipt and metadata digest. Changing the platform does not justify fitting preprocessing on unknown traffic or tuning on held-out test results.

The Kaggle workflow has been checked locally with synthetic CPU workers. Full Kaggle preparation, GPU allocation and performance remain to be validated in the real sessions.

Official references: [notebook resources and saving](https://www.kaggle.com/docs/notebooks), [GPU quota](https://www.kaggle.com/docs/efficient-gpu-usage), [Kaggle staff on Save & Run All](https://www.kaggle.com/product-feedback/532308).
