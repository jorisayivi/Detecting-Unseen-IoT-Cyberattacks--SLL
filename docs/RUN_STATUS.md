# Verified run status

## New extension submitted on 18 December

Both full extension notebooks have been submitted and checked as **RUNNING**, version 1:

| Saved job | New fits | New pretrains | Original-reference evaluations |
|---|---:|---:|---:|
| [`redaabid/iot-extension-v1-a/1`](https://www.kaggle.com/code/redaabid/iot-extension-v1-a) | 20 | 5 | 10 |
| [`redaabid/iot-extension-v1-b/1`](https://www.kaggle.com/code/redaabid/iot-extension-v1-b) | 16 | 4 | 8 |

Source pin: `1768edef9b3ad5384a6d5b186dab910831a2267f`. **No GPU pilots.** All 37 local tests passed; final changed extension components were checked again. The notebooks embed source and need no GitHub authentication. Each saved notebook schedules its entire batch independently of the laptop. See [the extension protocol](EXTENSION.md) and [machine-readable dated status](../configs/extension_run_registry.json).

New performance remains pending completed, verified outputs. The original 105-fit core below remains unchanged and complete. A 9.5-hour application cap per batch is a resource guard, not an ETA. Check live status before any retry; do not create duplicate versions because logs have not appeared yet.

## Completed original study

Snapshot: 2026-12-17T19:22:18.677295+00:00. All five saved training jobs and every expected stage have been verified. This is a dated snapshot, not a live dashboard.

**105/105 evaluated fits, 33/33 SSL pretraining checkpoints; zero missing core fits.** There are 96 neural fits and nine Isolation Forest fits. All experiments use training source `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`. The local source has 28 passing integrity/synthetic tests; those tests are separate from benchmark results.

| Kaggle reference | State | Expected fits | Verified fits |
|---|---|---:|---:|
| `redaabid/iot-main-recon-s17/1` | COMPLETE | 9 | 9 |
| `redaabid/iot-baseline-recon/1` | COMPLETE | 3 | 3 |
| `redaabid/iot-core-recon-completion/1` | COMPLETE | 33 | 33 |
| `redaabid/iot-core-web-mirai/1` | COMPLETE | 54 | 54 |
| `redaabid/iot-baselines-web-mirai/1` | COMPLETE | 6 | 6 |

Read [complete performance and interpretation](evidence/FULL_RESULTS.md), [the overview PDF](evidence/figures/full_study_overview.pdf), [source-linked metrics](evidence/full_study.json), and [three-seed aggregates](evidence/full_study_aggregate.json).

## Main conclusions

- Group masks improve limited-label AUROC on Recon and Web, but not Mirai.
- The primary metric is unfamiliar-family recall at the frozen 1% benign calibration target, with achieved test FPR reported. Gains on that metric are mixed.
- The masking controls do not establish a clear advantage from semantic group meaning.
- Total benign alerts remain much higher than novelty-only rejection; this is the main practical failure to address.
- The core supplies substantial material for the five-page report and video. Optional calibration/discovery/adaptation additions are not implemented results yet.

## Completed runtimes

The Recon completion batch took 2,806.14 seconds (46.8 minutes), Web/Mirai 3,237.26 seconds (54.0 minutes), and the final CPU baselines 703.14 seconds (11.7 minutes), measured inside the application. The GPU batches ran in parallel. Startup/output-persistence overhead is excluded from these batch counters. No core training job is still running.

## Verification and numerical provenance

All 105 metrics files have saved hashes and successful remote stage markers. Fit configurations, original training-source hash, known/unknown populations and selected-index hashes were checked. Each holdout uses the same selected records across methods and seeds. Pilots and synthetic fixtures are excluded. All 33 SSL checkpoints have successful stages, history and checkpoint artifacts.

The Mirai CPU and neural transforms differ only in mean/median/scale roundoff, with maximum absolute difference 4.45e-16. Original cache identities remain unchanged. Aggregation can explicitly audit this case with `--allow-transform-roundoff`, requiring exact metadata and selected-index hashes, exact other transform fields, valid recomputed original fingerprints, and <=1e-14 normalization drift. Default merging remains strict; training/resume guards are untouched. See the saved `normalization_roundoff_audit` in the full evidence.

## Final plotting collector

The CPU-only plotting job `redaabid/iot-final-results/1` has been submitted. Last checked status: **RUNNING** at 2026-12-17T21:32:13.540601+00:00. It does not add any trained fit; all 105 core fits are already verified. Its prediction-based curve outputs require their own completion check.

Compact metrics, conventional scores, three-seed aggregates and main/ablation PDFs are already available locally and in the repository. A CPU collection notebook can additionally read the saved prediction archives for ROC/precision-recall curves. Its five pinned inputs are:

```text
redaabid/iot-main-recon-s17/1
redaabid/iot-baseline-recon/1
redaabid/iot-core-recon-completion/1
redaabid/iot-core-web-mirai/1
redaabid/iot-baselines-web-mirai/1
```

Use the updated collection notebook with the explicit roundoff audit; an older embedded merger will correctly stop on the differing exact Mirai fingerprints. Collection does not retrain any model or consume GPU quota. The laptop need not stay on for a submitted saved collection job.

## Prepared data

Use `redaabid/iot-prepare-cli/1`. Its 309 pinned CSVs have source revision `dac6afc7c1f6242202abf6059932e4c4d166e662`. Of 46,649,056 raw rows, duplicate collapse and conflicting-family quarantine retain 14,830,486 unique records and 37 features. The prepared metadata SHA-256 is `1bc926d25898dc75205369dda202ef0724da49a08eca5194a45b6568752a63a3`. All eight arrays were verified earlier; no statistics were fitted globally. Each holdout fits its own transform on at most two million eligible known training rows and evaluates the full eligible test population.

Feature-hash-disjoint records do not establish independent captures, devices, chronology or live-network generalization. The filtered benchmark population and its limitations must remain explicit in the report.
