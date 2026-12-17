# First verified results: Recon held out

The complete study is now verified: **105 fits and 33 SSL pretraining checkpoints**. Read [full results](FULL_RESULTS.md). This page preserves the first Recon-only result set.

Read the [interpretation and one-page visual](ANALYSIS.md) for the distinction between promising ranking results and weak practical-threshold recall. The later [completion batches](../RUN_STATUS.md) are separate from this frozen first-result record.

Accuracy, precision, recall and F1 are now derived explicitly in [the metric guide](METRICS_AND_NEXT_METHOD.md), with [source-linked conventional metrics](first_recon_classic_metrics.json). The proposal's primary metric is held-out recall at the benign false-positive target; AUROC is secondary. The [Web/Mirai CPU evidence](cpu_web_mirai.json) adds six verified fits beyond this first result set.

These are preliminary real-data results, not a completed study. Nine neural fits for seed 17 and three Isolation Forest seeds passed remote success-marker, summary, source-identity and cache-fingerprint checks. Pilots and synthetic fixtures are excluded. The remaining 93 evaluated fits are not supplied by this result set.

The neural detector shown below is the predeclared one-prototype score. Entries are fractions, not percentages. Isolation Forest has no known-family classifier, so classifier metrics are not applicable. The complete detector metrics and source-linked identities are in [first_recon.json](first_recon.json).

| Method | Labels | Seed | AUROC | Unknown recall | Benign rejection | Total benign alerts | Known macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| independent_mask | 1% | 17 | 0.8474 | 0.0840 | 0.0097 | 0.2427 | 0.6137 |
| independent_mask | 10% | 17 | 0.6842 | 0.1207 | 0.0097 | 0.2531 | 0.6203 |
| independent_mask | 100% | 17 | 0.5670 | 0.0123 | 0.0101 | 0.2090 | 0.6499 |
| grouped_mask | 1% | 17 | 0.8759 | 0.0685 | 0.0101 | 0.1927 | 0.6308 |
| grouped_mask | 10% | 17 | 0.7212 | 0.1591 | 0.0101 | 0.1885 | 0.6372 |
| grouped_mask | 100% | 17 | 0.6200 | 0.1269 | 0.0095 | 0.2168 | 0.6479 |
| supervised_mlp | 1% | 17 | 0.7377 | 0.0847 | 0.0103 | 0.2564 | 0.5959 |
| supervised_mlp | 10% | 17 | 0.5693 | 0.1899 | 0.0093 | 0.1652 | 0.5754 |
| supervised_mlp | 100% | 17 | 0.5767 | 0.0837 | 0.0097 | 0.1775 | 0.6353 |
| isolation_forest | N/A | 17 | 0.6789 | 0.0388 | 0.0097 | N/A | N/A |
| isolation_forest | N/A | 29 | 0.6386 | 0.0408 | 0.0095 | N/A | N/A |
| isolation_forest | N/A | 43 | 0.6476 | 0.0410 | 0.0096 | N/A | N/A |

Interpretation: semantic masking has higher AUROC than the other two neural methods in this one-seed Recon comparison, but does not consistently give higher recall at the frozen threshold. Neural total benign alert rates are much larger than the approximately 1% novelty-rejection rate because classifier false alarms also contribute. These limitations need analysis and repeated seeds/holdouts; this is not evidence of deployment readiness or universal superiority.

The GPU notebook's final log timestamp is about 11.4 minutes and the main launcher reports about 9.7 minutes, on two Tesla T4s. The CPU notebook's final timestamp is about 6.2 minutes for all three baseline seeds. These measured durations are useful planning evidence, not guarantees for other held-out families or queue times. Each notebook's timestamp includes its startup/code, while the launcher/session fields describe narrower scopes; consult the JSON for exact values.
