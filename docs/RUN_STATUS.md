# Run status: 17 December 2026

This is a record of the terminal output shared at submission time. It is not a live view of Ruche. No completed real-data training results have been verified yet.

**Subsequent update:** SSH became unreachable and the team reports that support is shutting down Ruche following a security incident. No later job status has been recovered. The account's Kaggle screenshot shows GPU T4 x2 access and 30 hours remaining. Use [KAGGLE.md](KAGGLE.md) for the migration; do not infer completion from the earlier Slurm submission.

The Kaggle migration now has 19 passing local tests, including actual CPU child-worker execution of a synthetic nine-fit chunk, checkpoint identity checks, embedded-source loading, output publication and experiment accounting.

## Kaggle preparation and CLI handoff

Authenticated API inspection recovered the preparation receipts from `redaabid/iot-prepare-ciciot2023-full/1`. Their metadata digest matches the platform manifest. The latest version (2) has no saved output. Version 1 includes receipts and label/provenance arrays but is missing `features.npy`, so it cannot be used for training.

The recovered full-data audit reports 46,649,056 source rows, 15,185,778 unique feature-hash groups and 14,830,486 retained unique records with unambiguous family labels. It quarantines 355,292 conflicting hash groups covering 17,366,336 raw rows. This defines a filtered evaluation population; it is not a raw-traffic accuracy estimate. The split counts are 8,898,719 train, 1,483,951 development, 1,482,270 calibration and 2,965,546 test records. No model statistics were fitted during preparation.

The fresh private CPU-only preparation `redaabid/iot-prepare-cli/1` completed successfully. At 15:28 UTC on 17 December, the local controller verified all eight saved arrays, their NumPy shapes/dtypes and full byte lengths, the metadata digest and the pinned dataset revision. The saved feature matrix is 14,830,486 by 37 float64 values, 4,389,823,984 bytes including its header. The verified metadata SHA-256 is `1bc926d25898dc75205369dda202ef0724da49a08eca5194a45b6568752a63a3`.

The controller submitted `redaabid/iot-main-recon-s17`, version 1, with the verified preparation version pinned as input. Its remote status was observed RUNNING. It contains two SSL pretraining stages and nine downstream neural fits. The separate CPU-only job `redaabid/iot-baseline-recon`, version 1, was also submitted and observed RUNNING; it runs Isolation Forest for seeds 17, 29 and 43. These statuses do not establish completed model fits or performance scores. The remaining study chunks have not been submitted by this controller.

The local handoff has finished (`phase: gpu_submitted`). Both submitted remote jobs run independently of the laptop. Read `artifacts/kaggle_control/pipeline_state.json`, `verified_preparation.json` and the remote statuses for later progress.

## Completed checks

- Environment bootstrap and package checks passed.
- GPU diagnostic job 3108679 passed on a Tesla V100-PCIE-32GB, including a finite CUDA matrix multiplication.
- The downloader reported 309/309 files complete.
- Schema audit job 3108698 checked the first 2,000 rows of every CSV: 309 audited files, no errors. Sampled family counts are not full dataset counts.
- Twelve local tests passed, including synthetic CPU training, checkpoint reuse, novelty calibration, predictions and incomplete-result collection.
- The Bash launcher passed a simulated-scheduler check. That check submitted no real jobs.

## Submitted study

| Job ID | Purpose | Last observation |
|---|---|---|
| 3108713 | Full numeric audit, duplicate handling and partitions | Earlier output showed ingestion running; absent from the later queue snapshot. Check accounting for its final state. |
| 3108725 | Build holdout caches | Pending immediately after submission |
| 3108726 | GPU pilot and tests | Pending on dependency |
| 3108727 | GPU array, 60 tasks, at most four concurrent | Pending immediately after submission |
| 3108728 | Isolation Forest array, nine tasks, at most three concurrent | Pending immediately after submission |
| 3108729 | Aggregate results and plots | Pending on dependency |

Preparation's initial capacity scan reported **46,649,056 rows**. Final validated/deduplicated counts must come from prepared metadata. The study schedules 33 pretraining checkpoints, 96 neural fits and nine Isolation Forest fits; these counts describe scheduled work, not completed results.

## Where the running study lives

The existing study belongs to the account that submitted it. Shared access to these directories has not been verified; coordinate before using another member's runtime or submitting duplicate work.

```text
Runtime:       /gpfs/workdir/abidah/unseen-iot-ids
Study:         /gpfs/workdir/abidah/unseen-iot-ids/artifacts/study_v1
Frozen code:   study_v1/code
Logs:          study_v1/logs
Models:        study_v1/runs
Summary:       study_v1/results/completion.json
```

## Inspect the jobs

From the submitting Ruche account:

```bash
export IOT_PROJECT_DIR="${WORKDIR:?WORKDIR is not set}/unseen-iot-ids"
squeue -u "$USER"
sacct -j 3108713,3108725,3108726,3108727,3108728,3108729 --format=JobID,JobName,State,Elapsed,ExitCode
cat "$IOT_PROJECT_DIR/artifacts/study_v1/submission.env"
ls -lh "$IOT_PROJECT_DIR/artifacts/study_v1/logs"
```

Read cache/pilot logs once those jobs start. A normal dependency means the predecessor has not finished yet. A failed upstream job can block dependent training; inspect logs rather than submitting the same study again.

After collection, inspect:

```bash
cat "$IOT_PROJECT_DIR/artifacts/study_v1/results/completion.json"
```

The expected number of study fits is 105. Partial results can be useful, but missing seeds/methods must be disclosed before comparing means. Changes in the GitHub checkout do not change the already frozen study code.
