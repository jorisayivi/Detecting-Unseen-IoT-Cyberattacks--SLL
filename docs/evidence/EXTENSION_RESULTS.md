# Completed contrastive/Transformer extension

Verified 2026-12-18T02:25:47.986049+00:00. Both saved version-1 jobs are COMPLETE. There are **36/36 new training fits, 9/9 new pretraining checkpoints and 18/18 original-model postprocessing evaluations**, covering Recon/Web/Mirai and seeds 17/29/43. The original 105-fit study is unchanged. Across the project this is 141 distinct trained fits and 42 pretraining checkpoints; the 18 reused references are not new fits.

Source: `1768edef9b3ad5384a6d5b186dab910831a2267f`. All results use 10% of the capped known-training pool for fine-tuning. Each withheld family is excluded from preprocessing fitting, reconstruction, fine-tuning, checkpoint selection, prototypes and calibration. Tables show percentages, mean +/- sample standard deviation over all three seeds. No test-based seed selection is used.

## Main result: unfamiliar-attack recall

The original one-prototype detector uses a threshold fitted to a 1% benign calibration rejection target. This is novelty-only calibration, not a 1% total system alert guarantee. Actual test novelty FPR is included in the machine-readable results.

| Method | Recon | Web | Mirai |
|---|---:|---:|---:|
| Supervised MLP | 17.7 +/- 2.0 | 3.4 +/- 0.9 | 42.0 +/- 36.1 |
| Group-mask MLP | 14.3 +/- 1.7 | 5.7 +/- 0.5 | 18.8 +/- 8.8 |
| MLP + contrastive, no pretraining | 16.0 +/- 2.0 | 2.7 +/- 1.8 | 48.9 +/- 36.8 |
| Group-mask MLP + contrastive | 13.0 +/- 6.0 | 3.5 +/- 0.8 | 12.9 +/- 11.3 |
| Group-mask Transformer + CE | 15.6 +/- 6.7 | 5.1 +/- 3.0 | 1.7 +/- 2.1 |
| Group-mask Transformer + contrastive | 9.5 +/- 6.2 | 3.2 +/- 2.1 | 1.7 +/- 2.0 |

The new architectures/objectives do not provide a consistent primary-recall gain. The Transformer plus contrastive objective is worse on all three family means than the original group-mask MLP. Scratch contrastive MLP has higher Mirai mean recall, but its 36.8-point seed standard deviation prevents a strong improvement claim. Reconstruction pretraining and contrastive fine-tuning are not universally complementary.

## Supporting result: novelty AUROC

AUROC separates the withheld family from all known traffic over all score thresholds. It does not establish performance at the deployed low-false-alarm threshold.

| Method | Recon | Web | Mirai |
|---|---:|---:|---:|
| Supervised MLP | 59.8 +/- 4.4 | 56.8 +/- 1.6 | 94.2 +/- 1.1 |
| Group-mask MLP | 72.1 +/- 1.6 | 71.5 +/- 5.0 | 91.9 +/- 1.7 |
| MLP + contrastive, no pretraining | 75.8 +/- 1.4 | 77.9 +/- 9.5 | 93.1 +/- 4.4 |
| Group-mask MLP + contrastive | 81.7 +/- 3.3 | 89.0 +/- 2.4 | 88.5 +/- 12.0 |
| Group-mask Transformer + CE | 70.8 +/- 5.4 | 72.2 +/- 3.0 | 78.9 +/- 14.7 |
| Group-mask Transformer + contrastive | 85.2 +/- 3.5 | 78.1 +/- 7.7 | 70.9 +/- 16.4 |

For Recon and Web, adding contrastive fine-tuning to the group-mask MLP improves mean ranking AUROC, while unfamiliar recall at the calibrated operating point decreases. This operating-point mismatch is an important measured result. Mirai does not follow the same AUROC trend.

## Full-alert calibration: measured tradeoff

Both frozen original models and all new models receive the same separate rule. It allocates 0.5% benign calibration budget to novelty and 0.5% to attack confidence, with UNKNOWN taking priority. Calibration union rate is at most 1%; test rates are measured and need not be bounded by 1%.

The following table keeps the original group-mask MLP fixed and changes only the decision rule. Any non-benign output counts as an attack alert; an unseen attack called a familiar attack counts in binary malicious recall but not unfamiliar-attack recall.

| Held-out family | Benign alerts before | Benign alerts after | Unseen attacks alerted before | Unseen attacks alerted after | Known attacks alerted after |
|---|---:|---:|---:|---:|---:|
| Recon | 20.6% | 1.0% | 76.1% | 21.8% | 98.4% |
| Web | 21.4% | 0.9% | 79.2% | 11.5% | 95.0% |
| Mirai | 25.7% | 1.0% | 100.0% | 97.7% | 93.9% |

False alarms fall substantially, but detection of unseen Recon and Web attacks also falls sharply. Aggregate known-attack detection remains high; this record-level aggregate can be dominated by the benchmark's abundant flood traffic and is not proof of reliable unknown detection. The new rule is a transparent false-alarm control with a measured recall cost, not an unconditional improvement or deployment-ready detector.

## Verified artifacts and measured runtime

- Batch A: 20 fits, five pretrains, ten references; 91.6 application minutes.
- Batch B: 16 fits, four pretrains, eight references; 66.8 application minutes.
- The batches ran in parallel, each on two T4 GPUs. Startup and output-persistence overhead is outside these counters; their sum is not elapsed wall time or Kaggle quota usage.
- [Source-linked metrics and identities](extension_study.json), [three-seed aggregates](extension_study_aggregate.json), [per-run CSV](extension_study_all_runs.csv) and [calibration tradeoff](extension_calibration_tradeoff.json).
- [Recall and AUROC figure](figures/extension_performance.pdf), [calibration figure](figures/extension_calibration.pdf), and [combined two-page visual PDF](figures/extension_results.pdf).

Verification checked all 54 evaluation stages, nine pretraining stages and nine complete cases, source/configuration identities, full test counts, shared population hashes, finite histories/metrics, saved artifact presence and reproduction of the original 18 checkpoints' main results. Compact records have SHA-256 receipts. Model tensors and prediction archives were not downloaded for an independent local re-evaluation.

## What to put in the five-page report

Keep the proposal's masked-reconstruction comparison as the core. Use this extension as a controlled test of attention, contrastive geometry and total-alert calibration. Report primary recall and achieved false-alarm rate before supporting AUROC. Include the negative results and seed instability. The evidence supports a substantial course project with reproducible ablations; it does not support a claim of a new state-of-the-art algorithm or a general performance improvement.

No training remains in the approved core/extension matrix. Next work is selecting concise figures, integrating independently verified grouping/feedback results from Joris and Julian, writing the report and preparing the video. Do not add another test-driven architecture sweep. The requested step-by-step explanation remains a separate conversation when the user is ready.
