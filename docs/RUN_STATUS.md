# Run status: 17 December 2026

This is a record of the terminal output shared at submission time. It is not a live view of Ruche. No completed real-data training results have been verified yet.

**Subsequent update:** SSH became unreachable and the team reports that support is shutting down Ruche following a security incident. No later job status has been recovered. The account's Kaggle screenshot shows GPU T4 x2 access and 30 hours remaining. Use [KAGGLE.md](KAGGLE.md) for the migration; do not infer completion from the earlier Slurm submission.

The Kaggle migration now has 17 passing local tests, including actual CPU child-worker execution of a synthetic nine-fit chunk, checkpoint identity checks, output publication and experiment accounting. No real Kaggle dataset preparation or GPU run has completed yet.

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
