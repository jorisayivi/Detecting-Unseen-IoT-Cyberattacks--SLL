# Verified run status

Verified snapshot: 2026-12-17T15:53:05.462322+00:00. This document is not a live dashboard. Both first jobs are COMPLETE and their expected fits have been verified. See [first results](evidence/README.md).

| Kaggle reference | Version | Last verified state | Scope |
|---|---:|---|---|
| `redaabid/iot-prepare-cli/1` | 1 | COMPLETE; saved arrays verified | Full prepared dataset |
| `redaabid/iot-main-recon-s17` | 1 | COMPLETE; 9/9 fits verified | Two SSL pretrains, nine neural fits |
| `redaabid/iot-baseline-recon` | 1 | COMPLETE; 3/3 fits verified | CPU Isolation Forest, seeds 17/29/43 |

The remaining study chunks have not been submitted by the local controller. Its handoff is finished (`gpu_submitted`); both submitted remote jobs continue without the laptop. This cleanup changes no running source copy.

## Prepared data evidence

- Source: 309 pinned CSVs, revision `dac6afc7c1f6242202abf6059932e4c4d166e662`.
- 46,649,056 source rows; 15,185,778 unique retained-feature hashes.
- 355,292 conflicting-family hash groups cover 17,366,336 raw rows and are quarantined.
- 14,830,486 retained unique records; 37 feature columns.
- Train/development/calibration/test: 8,898,719 / 1,483,951 / 1,482,270 / 2,965,546.
- All eight saved arrays passed NumPy shape/dtype and complete byte-length checks.
- `features.npy`: float64 `(14830486, 37)`, 4,389,823,984 bytes including header.
- Prepared metadata SHA-256: `1bc926d25898dc75205369dda202ef0724da49a08eca5194a45b6568752a63a3`.
- No model statistics fitted during global preparation.

Use this pinned preparation, not earlier browser versions with missing feature output. Preparation is not a trained-model result.

## Current training evidence and timing

The core implementation has 19 passing local synthetic tests. These include actual small CPU training and checkpoint/identity checks, but are not CICIoT2023 benchmark scores.

The GPU notebook's final log timestamp is 681.14 seconds (about 11.4 minutes), including its setup/code. The actual main launcher reports 580.01 seconds (about 9.7 minutes). Its hardware receipt confirms two Tesla T4 GPUs and PyTorch 2.11.0+cu130. The CPU notebook's final timestamp is 372.63 seconds (about 6.2 minutes); its three session durations total 320.00 seconds. These are measured runtimes for this first holdout, not guarantees for other jobs or queue times.

All nine neural fits and three CPU fits have successful remote markers, complete application summaries, zero worker exit codes, matching original source hashes and one shared cache fingerprint. Pilots and fixtures are excluded. Twelve of 105 planned fits are verified; 93 remain. The remaining chunks are not automatically queued.

The completed first jobs embed source `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`. Cleanup/new notebooks use a newer pin. To continue an old run, retain its original notebook, pin, configuration and checkpoint identity.

## Check status and retrieve evidence

```powershell
kaggle kernels status redaabid/iot-main-recon-s17
kaggle kernels status redaabid/iot-baseline-recon
kaggle kernels logs redaabid/iot-main-recon-s17
kaggle kernels output redaabid/iot-main-recon-s17 -p artifacts/first_results --file-pattern '.*(session_summary|completion|metrics|history)\.json$'
```

For a main chunk, inspect actual `session_summary.json`: status complete, nine completed fits, no failed exits. For the CPU notebook, inspect all three per-seed summaries. Then use [NEXT_STEPS.md](NEXT_STEPS.md). The original 105-fit study is not complete merely because one notebook finishes.
