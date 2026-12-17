# Complete core-study results

Verified: 2026-12-17T19:22:18.677295+00:00. **105/105 fits, 33/33 SSL pretraining checkpoints; zero missing fits.** All five training jobs are COMPLETE. Checkpoints, metrics, successful stages, original training source/configuration and evaluation populations were checked. Training source is `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`.

The proposal prioritizes unknown recall at the frozen benign calibration threshold. AUROC is supporting evidence. Comparison tables show means and sample standard deviations across seeds 17/29/43; the conventional-metric table shows seed means. No best-test seed or method was selected.

## Primary result at the fixed 10% label budget

| Unseen family | Supervised MLP recall (%) | Random-mask SSL recall (%) | Group-mask SSL recall (%) |
|---|---:|---:|---:|
| Recon | 17.7 +/- 2.0 | 14.1 +/- 1.8 | 14.3 +/- 1.7 |
| Web | 3.4 +/- 0.9 | 4.5 +/- 0.7 | 5.7 +/- 0.5 |
| Mirai | 42.0 +/- 36.1 | 9.4 +/- 10.6 | 18.8 +/- 8.8 |

Group masking improves recall over random masks on Web and Mirai here, with little difference on Recon. It beats supervised recall on Web, but not Recon or Mirai. Mirai supervised results have very large seed variability. This does not establish universal superiority of the proposed approach.

## Limited-label ranking: 1% labels, primary detector

| Unseen family | Supervised AUROC | Random-mask AUROC | Group-mask AUROC |
|---|---:|---:|---:|
| Recon | 0.758 +/- 0.020 | 0.802 +/- 0.040 | 0.875 +/- 0.049 |
| Web | 0.637 +/- 0.048 | 0.759 +/- 0.017 | 0.837 +/- 0.026 |
| Mirai | 0.896 +/- 0.057 | 0.918 +/- 0.011 | 0.870 +/- 0.049 |

The Recon/Web ranking advantage repeats across seeds. Mirai favors other methods. Better ranking alone has not solved recall at the chosen benign threshold.

## Conventional metrics: group masks, 10% labels

| Family | Known classifier accuracy (%) | Unknown precision (%) | Unknown recall (%) | Unknown F1 (%) | Total benign alerts (%) |
|---|---:|---:|---:|---:|---:|
| Recon | 77.4 | 43.5 | 14.3 | 21.4 | 20.6 |
| Web | 78.2 | 0.4 | 5.7 | 0.8 | 21.4 |
| Mirai | 72.8 | 88.7 | 18.8 | 30.4 | 25.7 |

Classifier accuracy uses known test records before novelty rejection. Unknown precision treats every familiar family, including familiar attacks, as negative. It is not malicious-alert precision. Novelty benign rejection is about 1%; total benign alerts of roughly 21-26% for these group models are much higher because classifier errors also count. Current operational quality is weak.

## What the ablations say

| Policy | Masked fraction | Recall (%) | AUROC |
|---|---:|---:|---:|
| independent_mask | 0.30 | 14.1 +/- 1.8 | 0.676 +/- 0.038 |
| grouped_mask | 0.30 | 14.3 +/- 1.7 | 0.721 +/- 0.016 |
| independent_mask | 0.15 | 13.2 +/- 4.7 | 0.681 +/- 0.032 |
| independent_mask | 0.50 | 14.9 +/- 3.8 | 0.702 +/- 0.059 |
| grouped_mask | 0.15 | 13.0 +/- 4.3 | 0.703 +/- 0.043 |
| grouped_mask | 0.50 | 16.0 +/- 2.4 | 0.697 +/- 0.044 |
| shuffled_groups | 0.30 | 16.7 +/- 1.4 | 0.711 +/- 0.040 |

Semantic groups have no convincing demonstrated advantage over arbitrary groups. At 30% masking, shuffled groups have higher mean recall than semantic groups; at 50%, where marginal exposure is matched in expectation, AUROCs are nearly equal. Three seeds and these differences do not justify a statistical superiority claim. This is a useful negative finding, not a reason to hide the controls.

## Is there enough project material?

**Yes.** The core includes an audited 14.83-million-record prepared population, three unseen families, three label budgets, three neural approaches, an independent baseline, three seeds, masking controls and four neural novelty scores. It supports a substantial five-page report and results video. The main conclusion should explain where representation gains occur and why they do not guarantee effective operating-point detection.

Start the report now. Prioritize final alert calibration and the separate analyst-feedback adaptation component for a practical extension; further architecture sweeps are lower priority. These extensions are not yet implemented or evaluated and must not be claimed as completed contributions.

## Provenance detail

The Mirai CPU and neural caches use exactly the same selected-index hashes and other population metadata. Mean/median/scale values differ by at most 4.45e-16, giving different exact fingerprints. Both fingerprints and every original identity remain unchanged. The aggregation audit explicitly accepts only <=1e-14 absolute normalization differences, with all other transform and population fields exact. Training/resume guards are unchanged. See `normalization_roundoff_audit` in [full_study.json](full_study.json).

## Artifacts

- [Main overview PDF](figures/full_study_overview.pdf) and [ablation PDF](figures/full_study_ablations.pdf).
- [All source-linked metrics](full_study.json), [three-seed aggregates](full_study_aggregate.json), [conventional metrics](full_study_classic_metrics.json).
- [Metric definitions and proposed next method](METRICS_AND_NEXT_METHOD.md).
- [Figure/table builder](../../tools/build_results_overview.py).
