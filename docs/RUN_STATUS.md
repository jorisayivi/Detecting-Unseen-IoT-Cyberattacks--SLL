# Verified run status

## Complete extension verified on 18 December

Snapshot: 2026-12-18T02:25:47.986049+00:00. Both saved version-1 jobs are **COMPLETE**, with all expected stages and artifacts verified.

| Saved job | New fits verified | Pretrains verified | Original-reference evaluations verified | Application runtime |
|---|---:|---:|---:|---:|
| [`redaabid/iot-extension-v1-a/1`](https://www.kaggle.com/code/redaabid/iot-extension-v1-a) | 20/20 | 5/5 | 10/10 | 91.6 min |
| [`redaabid/iot-extension-v1-b/1`](https://www.kaggle.com/code/redaabid/iot-extension-v1-b) | 16/16 | 4/4 | 8/8 | 66.8 min |

Total: **36 new fits, nine pretraining checkpoints and 18 original-reference evaluations**, three seeds for each of Recon/Web/Mirai at 10% fine-tuning labels. Source pin: `1768edef9b3ad5384a6d5b186dab910831a2267f`. No GPU pilots. All 37 local tests passed before submission. The original 105-fit core below remains unchanged.

Read [complete extension results](evidence/EXTENSION_RESULTS.md), [two-page visual PDF](evidence/figures/extension_results.pdf), [source-linked evidence](evidence/extension_study.json) and [machine-readable status](../configs/extension_run_registry.json). No training remains in the approved matrices; do not resubmit these jobs.

The results do not establish a consistent recall gain from attention or contrastive training. The fixed group-mask MLP's total benign alerts fall from 20.6/21.4/25.7% to 0.96/0.93/0.98% for Recon/Web/Mirai after full-alert calibration. This costs unseen-attack binary recall: 76.1/79.2/100% becomes 21.8/11.5/97.7%. Report both sides of that tradeoff.

Verification downloaded 337 compact records with SHA-256 receipts, checked source/configuration and exact population identities, successful stages, finite histories and metrics, remote checkpoint/prediction presence and reproduction of the original 18 reference evaluations. Tensor and full prediction payloads were not independently reevaluated locally. The two runtime counters exclude startup/output persistence and are not summed elapsed time or GPU quota.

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
- The core and completed extension supply substantial material for the five-page report and video. Calibration is now measured; discovery/adaptation remains a separate team contribution pending its own verified results.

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
