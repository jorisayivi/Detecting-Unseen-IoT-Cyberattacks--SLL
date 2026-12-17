# Run the complete study on Ruche

Preparation job **3108713** was running when this guide was written. Its capacity scan found 46,649,056 rows; this is not yet the final deduplicated count. Do not submit preparation again.

## Existing study

The first study is already submitted. See [run status](RUN_STATUS.md) before launching anything. Do not submit the same workload again.

For a new study, clone your fork into a separate code directory. On Ruche:

```bash
git clone https://github.com/jorisayivi/Detecting-Unseen-IoT-Cyberattacks--SLL.git ~/unseen-iot-ids-code
cd ~/unseen-iot-ids-code
export IOT_PROJECT_DIR="${WORKDIR:?WORKDIR is not set}/unseen-iot-ids"
export IOT_RUN_ROOT="$IOT_PROJECT_DIR/artifacts/study_v2"
bash hpc/submit_overnight.sh --prepare-job 3108713
```

Use the current preparation job ID if it is still running. A completed prepared dataset with `_SUCCESS` is reused automatically. See [SETUP.md](SETUP.md) for first-time environment and dataset setup. Do not rerun bootstrap or download on an already prepared shared environment without coordinating with the group.

The launcher copies the code into a frozen study directory and submits five scheduler entries: CPU cache preparation, a GPU pilot, a 60-task GPU array, a nine-task CPU array, and result collection. The study defaults to `$IOT_PROJECT_DIR/artifacts/study_v1`. Closing SSH does not cancel submitted batch jobs. Do not edit the copied study code after submission.

Dependencies wait for successful preparation and cache generation. The GPU array also waits for a successful three-model pilot and the test suite. The CPU baselines need only the caches. The collector runs after both arrays end and lists any missing fits rather than presenting a partial study as complete.

The launcher refuses duplicate initialization of the same study directory. It records each submitted job ID immediately; a partial submission remains inspectable in `submission.env`.

## What runs

| Study | Pretraining | Neural fits | CPU fits |
|---|---:|---:|---:|
| Recon, Web, Mirai held out; 1%, 10%, 100% labels; seeds 17, 29, 43 | 18 | 81 | 9 |
| Recon, 10% labels; masks 15% and 50%; both masking methods; three seeds | 12 | 12 | 0 |
| Recon, 10% labels; shuffled groups with the same group sizes; three seeds | 3 | 3 | 0 |
| Total, excluding pilot | **33** | **96** | **9** |

There are 60 GPU pipelines because each main SSL pipeline reuses its pretrained encoder across all three label budgets. Each fine-tuning budget starts from that encoder, not from another budget's fine-tuned model. Supervised models have no pretraining. The pilot is separate and excluded from study summaries.

Each neural fit evaluates one and three prototypes, softmax confidence and energy (fixed temperature 1), without further training. The predeclared main detector is **one prototype per known class**. Report other scores as controls, not a test-selected winner. The three holdouts are separate benchmark experiments, not independent external datasets.

## Resource settings

Defaults: four concurrent one-GPU jobs on `gpu`, three concurrent eight-core CPU baselines, 32 GB host RAM per GPU task, and a 12-hour maximum per GPU pipeline. A running task may finish much sooner through early stopping. Queue delay and full-run throughput are not yet measured. The pilot checks execution, not convergence or scientific quality.

To change concurrency or GPU partition, export variables **before** launching, for example:

```bash
export IOT_GPU_PARALLEL=8
export IOT_GPU_PARTITION=gpua100
```

Use settings your account can access. The verified GPU so far is a V100 32 GB on `gpu_test`; A100 access has not been tested.

The shared training pool is capped at two million eligible known records per holdout, with rare families retained. The entire eligible deduplicated test population is evaluated. `IOT_TRAIN_CAP=0` requests the entire known training pool and substantially increases runtime and memory. The chosen cap is fixed across methods and label budgets, recorded in cache metadata, and should be reported.

Maximum epochs: 30 pretraining and 60 fine-tuning; patience 7. Batch size 4,096; AdamW learning rate 0.001, weight decay 0.0001; gradient norm clipped to 5. All can be inspected in saved identities; epoch limits and batch size can be overridden before launch using `IOT_PRETRAIN_EPOCHS`, `IOT_FINETUNE_EPOCHS`, `IOT_BATCH_SIZE`.

## Monitor before leaving

```bash
cat "$IOT_PROJECT_DIR/artifacts/study_v1/submission.env"
squeue -u "$USER"
ls -lh "$IOT_PROJECT_DIR/artifacts/study_v1/logs"
```

Read the cache and pilot logs as they appear. A `Dependency` state is normal while their predecessor runs. `DependencyNeverSatisfied` means an upstream job failed; inspect its log. Job IDs and exit codes can be checked with:

```bash
sacct -u "$USER" --starttime=2026-12-17 --format=JobID,JobName,State,Elapsed,ExitCode
```

Do not silently continue a failed pilot. Correct the error first. Keep earlier evidence; use a new `IOT_RUN_ROOT` for a code/configuration revision. Do not recursively remove the dataset or environment.

## Tomorrow's files

```bash
cat "$IOT_PROJECT_DIR/artifacts/study_v1/results/completion.json"
ls "$IOT_PROJECT_DIR/artifacts/study_v1/results"
```

The collector writes per-run CSVs, means/sample SD, label-efficiency plots, ablations and fixed-example ROC/PR curves. It does not invent results for failed runs. Some scheduler limits can leave tasks pending overnight; inspect completion before drawing conclusions. The expected total is **105 study fits**, not counting pretrained checkpoints separately.

Download the compact results folder from Windows PowerShell:

```powershell
scp -r abidah@ruche.mesocentre.universite-paris-saclay.fr:/gpfs/workdir/abidah/unseen-iot-ids/artifacts/study_v1/results ".\ruche_results"
```

For further analysis, checkpoints, actual class counts, epoch histories, full test scores, sampled embeddings and calibration scores remain in the study directory. Test embedding samples are for visualization; metrics use all cache test rows.

## Interpretation rules

- Unknown-family rows never fit preprocessing, pretraining, fine-tuning, early stopping, prototypes or thresholds. The integrity audit can inspect labels globally to quarantine conflicting duplicate vectors.
- Fine-tuning uses nested labeled training subsets. Benchmark labels also construct balanced pools and labeled development/calibration sets; this is not an end-to-end annotation-cost estimate. All methods share those resources.
- The random-feature control matches per-example hidden counts. At mask fraction 30%, per-column hiding probabilities can differ. The 50% mask ablation also matches marginal hiding rates in expectation, helping assess that confound. Shuffled groups preserve sizes but not every column's hiding frequency.
- One prototype per family uses a globally standardized embedding distance. Thresholds reject strictly above the 99th percentile of benign calibration scores. Test benign rejection and total alerts can exceed 1%; report both, plus rejection of known attack classes.
- Nearest known prototype is context for an analyst, not proof of the unknown attack's identity. Unknown is a single rejection label, not a new attack taxonomy.
- Hash-disjoint evaluation prevents identical retained vectors crossing splits, but does not establish independence between captures/devices or robustness to live distribution shifts.
- Improved performance is a hypothesis. Honest null/negative results with the right controls can support a strong class project.

References: [Slurm arrays](https://slurm.schedmd.com/job_array.html), [Isolation Forest scoring](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html), [energy scoring](https://papers.neurips.cc/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html).
