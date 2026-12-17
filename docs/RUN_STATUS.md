# Verified run status

Snapshot: 2026-12-17T16:18:29.832406+00:00. This is a dated snapshot, not a live dashboard.

**12 of 105 fits are verified; all 93 remaining fits are submitted in three saved completion batches.** All three reached RUNNING. Do not launch the individual unsubmitted job folders for those same chunks. Read [first-result analysis](evidence/ANALYSIS.md) and [the metric evidence](evidence/README.md).

| Kaggle reference | Version | Last state | Expected fits | Verified fits |
|---|---:|---|---:|---:|
| `redaabid/iot-prepare-cli` | 1 | COMPLETE; saved arrays verified | Preparation | Not a fitted model |
| `redaabid/iot-main-recon-s17` | 1 | COMPLETE | 9 | 9 |
| `redaabid/iot-baseline-recon` | 1 | COMPLETE | 3 | 3 |
| `redaabid/iot-core-recon-completion` | 1 | RUNNING | 33 | Not yet verified |
| `redaabid/iot-core-web-mirai` | 1 | RUNNING | 54 | Not yet verified |
| `redaabid/iot-baselines-web-mirai` | 1 | RUNNING | 6 | Not yet verified |

## What is running

- Recon completion: main seeds 29/43 (18 neural fits), plus masking-rate/shuffled-group ablations for seeds 17/29/43 (15 fits): **33**.
- Web/Mirai: both held-out families, seeds 17/29/43, all three neural methods and label budgets: **54**.
- CPU baselines: Web/Mirai, seeds 17/29/43: **6**.

The 93 fits include 87 neural and six CPU fits, with 31 remaining SSL pretraining stages. Together with the first runs, the planned total is 96 neural fits, nine CPU fits and 33 pretraining checkpoints.

Each completion notebook schedules every one of its chunks inside the saved remote job. **The laptop can be turned off.** No local controller is needed to start the remaining seeds. Collecting results or submitting a recovery job requires a connected terminal later. Further automatic collection is not scheduled.

Every training job uses the original source `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`. The completion builder was published as `89a4b79`; it changes scheduling only. Model code, numerical configuration, 2M known-training cap, full test population, maximum 30/60 epochs, early stopping and calibration are unchanged. Builder/notebook validation confirmed exact training-source hash equality with the first runs. All **21 local synthetic tests passed**. They are separate from benchmark results.

At submission, Kaggle reported **29.81 GPU hours remaining**. The first GPU job took about 11.4 minutes for nine fits; the first CPU job took about 6.2 minutes for three fits. A rough completion estimate for the new parallel batches is **1-3 hours**, subject to startup, queueing and different holdouts. Each batch has a nine-hour application budget and an eleven-hour remote timeout; the guards preserve completed chunks if interrupted. These limits are not expected runtimes.

## Check live status

Use the installed `kaggle` CLI, or its full path `.tools/kaggle-cli/Scripts/kaggle.exe` from the original workspace:

```powershell
kaggle kernels status redaabid/iot-core-recon-completion/1
kaggle kernels status redaabid/iot-core-web-mirai/1
kaggle kernels status redaabid/iot-baselines-web-mirai/1
kaggle quota
```

After a job ends, retrieve summaries, identities, metrics and histories. Inspect the remote `batch_summary.json`, per-chunk `session_summary.json` and worker logs. A Kaggle COMPLETE status alone is insufficient: the application must report 33/54/6 completed fits respectively, successful stage markers, no worker failures, matching frozen source and cache fingerprints. Do not overwrite a partial predecessor or bypass identity checks when recovering it.

## Final collection

After all batches are verified, attach these five version-1 outputs to the results collection notebook:

```text
redaabid/iot-main-recon-s17/1
redaabid/iot-baseline-recon/1
redaabid/iot-core-recon-completion/1
redaabid/iot-core-web-mirai/1
redaabid/iot-baselines-web-mirai/1
```

Use `merge_kaggle_results.py` to collect all nested chunks. The original final-results job folder lists individual jobs that were never submitted; regenerate its input list before using it. Verify **105 completed fits, zero missing**, all three seeds per comparison and the same eligible test population within each holdout. Then analyze seed variability, semantic-mask controls, per-type recall, classifier false alarms and cost before writing the report/video. See [next steps](NEXT_STEPS.md).

## Prepared data evidence

- Source: 309 pinned CSVs, revision `dac6afc7c1f6242202abf6059932e4c4d166e662`.
- 46,649,056 source rows; 15,185,778 unique retained-feature hashes.
- 355,292 conflicting-family hash groups cover 17,366,336 raw rows and are quarantined.
- 14,830,486 retained unique records; 37 feature columns.
- Train/development/calibration/test: 8,898,719 / 1,483,951 / 1,482,270 / 2,965,546.
- All eight arrays passed shape/dtype and complete byte-length checks.
- `features.npy`: float64 `(14830486, 37)`, 4,389,823,984 bytes including header.
- Prepared metadata SHA-256: `1bc926d25898dc75205369dda202ef0724da49a08eca5194a45b6568752a63a3`.
- No model statistics fitted during global preparation.

Use `redaabid/iot-prepare-cli/1`, not earlier browser outputs with a missing feature matrix. Hash-disjoint records do not establish independent captures, devices or deployment conditions.
