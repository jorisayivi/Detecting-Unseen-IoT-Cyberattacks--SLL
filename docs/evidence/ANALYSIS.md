# What the first results establish

The later full 105-fit study is complete. Read [the complete three-seed conclusions](FULL_RESULTS.md); the Recon-only example below is historical.

Scope: Recon is completely withheld; neural seed 17 only. Nine neural fits and three Isolation Forest seeds are verified. All numbers below come from [the saved evidence](first_recon.json), not from currently running jobs. The [one-page visual](figures/first_recon_analysis.pdf) puts the main tradeoffs together; [plot source](../../tools/plot_first_results.py).

Metric priority: the proposal's primary outcome is **unfamiliar-attack recall at the 1% benign calibration target**, with achieved test FPR reported. AUROC is a supporting ranking measure. Read the [full metric explanation and conventional scores](METRICS_AND_NEXT_METHOD.md); higher AUROC alone does not establish success on the primary outcome. The later [six CPU results](cpu_web_mirai.json) are separate from this frozen first-Recon record.

## Promising evidence for masked learning

The primary detector uses one prototype per known class. Its unknown-family AUROC is:

| Fine-tuning labels | Supervised MLP | Random masks | Traffic group masks |
|---|---:|---:|---:|
| 1% | 0.738 | 0.847 | **0.876** |
| 10% | 0.569 | 0.684 | **0.721** |
| 100% | 0.577 | 0.567 | **0.620** |

At 1% labels, the group model gains 0.138 AUROC over supervised learning and 0.029 over random masking. This is encouraging for the proposal's limited-label representation-learning question. It is one neural seed on one family, so it does not yet establish a repeatable advantage. These percentages refer to the capped known-training pool: the group model's 1% fit uses 20,003 labeled records, not 1% of the raw 46.6 million rows.

Three Isolation Forest seeds give AUROCs 0.679, 0.639 and 0.648, with unfamiliar-attack recalls near 4% at their frozen thresholds. This is a separate novelty baseline, not a component inside the neural model.

## The practical detection limitation

Good AUROC does not guarantee good recall at a particular threshold. The threshold targets 1% benign calibration rejection. At 10% labels:

| Method | Unknown recall | Benign novelty rejection | Total benign alerts | Known macro-F1 after rejection |
|---|---:|---:|---:|---:|
| Supervised MLP | 19.0% | 0.93% | 16.5% | 0.575 |
| Random masks | 12.1% | 0.97% | 25.3% | 0.620 |
| Traffic group masks | 15.9% | 1.01% | 18.9% | 0.637 |

The group model improves overall ranking and known macro-F1 here, but the supervised model rejects more unknown records at this operating point. At 1% labels the group model rejects only 6.85% of Recon records as unfamiliar. We must report that result alongside its 0.876 AUROC.

The approximately 1% target applies to novelty rejection alone. A benign record can also raise an alert when the known-family classifier predicts an attack. Counting either event gives the much larger total benign alert rate above. The current system is not ready for operational deployment.

Recognizing an unfamiliar family and flagging an attack as malicious are different outcomes. For example, the 10%-label group model rejects 15.9% of Recon as unfamiliar but flags 76.3% as malicious when predictions of any known attack also count. Those predictions do not identify the true unseen family. Neither metric should be substituted for the other.

## Detector controls reveal another important distinction

All of these controls were specified before the first results and reuse the same fitted encoder. At 10% labels:

| Detector | Supervised AUROC | Random-mask AUROC | Group-mask AUROC | Group-mask unknown recall |
|---|---:|---:|---:|---:|
| One prototype, primary | 0.569 | 0.684 | 0.721 | 15.9% |
| Three prototypes | 0.757 | 0.840 | 0.872 | 11.7% |
| Softmax uncertainty | 0.777 | 0.749 | 0.751 | 1.45% |
| Energy, temperature 1 | 0.969 | 0.969 | 0.967 | 5.93% |

Energy has very high global AUROC without a matching gain at the strict threshold. AUROC compares unknown traffic with all known traffic; the operating threshold is calibrated against benign traffic alone. A known-mixture ranking metric and a benign false-alarm constraint answer different questions. Comparing score distributions for benign, known attacks and withheld attacks will help explain the gap. This analysis must not become test-based threshold tuning or replacement of the declared primary detector.

Increasing fine-tuning labels also reduces prototype AUROC in this first run. A possible explanation is that classification fine-tuning changes embedding geometry; another is a mismatch between a simple prototype and multimodal classes. These are hypotheses, not established causes. The repeated seeds, three-prototype control and other held-out families are needed before making that interpretation.

## Experiments now submitted

The [completion builder](../../tools/build_completion_jobs.py) retains the exact original embedded source and verifies that the three batches cover precisely the 93 missing fits. It changes scheduling only. Training caps, maximum epochs, early stopping, label subsets, splits, prototype fitting and calibration remain fixed.

| Saved Kaggle job | Evaluated fits | Question |
|---|---:|---|
| `redaabid/iot-core-recon-completion/1` | 33 | Repeat main results at seeds 29/43; run 15/30/50% masking and shuffled-group controls at all three seeds |
| `redaabid/iot-core-web-mirai/1` | 54 | Does the result generalize when Web or Mirai is the unfamiliar family? All three seeds and label budgets |
| `redaabid/iot-baselines-web-mirai/1` | 6 | Complete the independent Isolation Forest baselines for Web and Mirai |

These are submitted fits, not completed results. See [run status](../RUN_STATUS.md) for the dated verification. Each saved job schedules its own chunks, so a local laptop does not need to remain on.

## What will make the core project successful

1. Verify every expected fit, source/cache identity and success marker. Report missing runs rather than filling them in.
2. Report the three seeds together, with mean and sample standard deviation for each family, method, budget and detector. Pair method comparisons by seed; do not select the most favorable seed or budget.
3. Test whether semantic grouping helps beyond mask quantity and arbitrary group structure. The 50% mask control and shuffled groups are essential before attributing improvements to group meaning; 30% masks can have different per-column exposure.
4. Explain the operational tradeoff using unfamiliar-attack recall, achieved benign rejection, total benign alerts, known-class confusion and per-attack-type recall. Include cost and data-provenance limitations.
5. Write a five-page CVPR report and a clear results video around supported findings, including negative results. A credible class project can show where the proposed idea helps and where it fails. It does not require inventing an entirely new learning paradigm.

Our domain-specific contribution is group-masked traffic representation learning with deliberate controls, evaluated under strict family exclusion and limited labels. Masked SSL and prototype detection are established ingredients. We should describe the work as an evaluated adaptation and empirical contribution, without claiming a world-first algorithm. The duplicate/conflicting-label audit and transparent operational analysis strengthen that contribution. The core can stand on its own; optional teammate extensions do not need to delay it.

The next checkpoint is completion of these batches. Then merge all five saved outputs, check the full 105-fit matrix, generate the final plots, and write the report from those verified tables. Further training is justified by an identified failure or missing comparison, not by a need to search for a better test score.
