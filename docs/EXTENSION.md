# Final extension: contrastive learning and tabular attention

The user approved implementation and GPU submission on 18 December 2026, and explicitly requested **no GPU pilots**. This is a separate follow-up to the 105 completed core fits. New implementation is not evidence of improved benchmark performance; new metrics must come from completed saved runs.

Submitted saved jobs: [batch A](https://www.kaggle.com/code/redaabid/iot-extension-v1-a) and [batch B](https://www.kaggle.com/code/redaabid/iot-extension-v1-b), both version 1, using source `1768edef9b3ad5384a6d5b186dab910831a2267f`. Both are now COMPLETE: 36/36 new fits, 9/9 pretrains and 18/18 reference evaluations are verified. Read [the full results](evidence/EXTENSION_RESULTS.md) and [visual PDF](evidence/figures/extension_results.pdf). No consistent primary-recall gain was established; calibration has a substantial recall cost. See [dated run status](RUN_STATUS.md). The two self-contained notebooks are [A](../notebooks/05_extension_a.ipynb) and [B](../notebooks/06_extension_b.ipynb). Do not rerun them while the saved jobs are active.

## What changes

The original masked MLP is kept byte-for-byte unchanged. The extension compares it with a small tabular transformer and adds a supervised contrastive objective during fine-tuning. Both architectures produce 64-dimensional embeddings, use the same reconstruction output contract and use one known-family prototype for the main novelty score.

| Component | Location | Purpose |
|---|---|---|
| Feature tokenizer and transformer | `iotids/extension.py` | 37 measurement tokens plus CLS, two blocks, four heads, width 64, FFN width 256 |
| Contrastive objective | `iotids/extension.py` | Pull same-known-class dropout views together and separate different known classes |
| Full-alert calibration | `iotids/extension.py` | Account for both unfamiliar and known-attack alerts in the benign alert budget |
| Exact data/checkpoint import | `scripts/extension_inputs.py` | Reuse original preprocessing and indexed populations without refitting or relaxing fingerprints |
| Pretraining/fine-tuning/evaluation | `scripts/train_extension.py` | Known-only checkpoint selection, then full test evaluation |
| Remote two-GPU scheduling | `scripts/extension_session.py` | Execute all cases in a saved Kaggle job; no laptop controller |
| Collection | `scripts/collect_extension.py` | Reject incomplete comparisons and aggregate available seeds |

## Learning procedure and fairness

Pretraining reconstructs the same masked feature groups with the original type-specific losses. Original MLP pretraining checkpoints are imported only after verifying source/configuration, family, seed, success markers and the exact cache fingerprint. The transformer is pretrained from scratch under the same maximum 30 epochs and known-development reconstruction selection.

Fine-tuning uses the same nested 10% labeled subset, maximum 60 epochs, batch size 4096, class-weighted cross-entropy and seven-epoch early-stopping patience. The new objective is `weighted CE + 0.1 * SupCon`, temperature 0.1. Two independent dropout passes provide views without changing the input measurements. Positives include other views with the same available known-family label. The normalized encoder output directly receives the metric objective; this is a joint-training adaptation, not an exact reproduction of the original SupCon paper's projection-head/frozen-classifier procedure. Contrastive similarity calculations are chunked, not restricted to different negative subsets.

The MLP retains the original FP32 optimizer recipe and learning rate 0.001. Both transformer objective controls use the same fixed learning rate 0.0003 and automatic mixed precision for training. Report this optimization difference; a cross-architecture result is not a causal proof about attention alone. Inference and original-reference reproduction use FP32. No checkpoint, hyperparameter, epoch or seed is selected using withheld test labels.

## Declared matrix

Each of Recon/Web/Mirai is held out in turn, with seeds 17/29/43 and 10% fine-tuning labels. The excluded family never enters reconstruction training, normalization, contrastive positives, fine-tuning, early stopping, prototypes or calibration.

| Variant | Status in this comparison |
|---|---|
| Original supervised MLP | Reproduce and evaluate the new alert rule; no retraining |
| Original grouped-mask MLP | Reproduce and evaluate the new alert rule; no retraining |
| MLP from scratch plus contrastive fine-tuning | New fit; checks whether pretraining is needed |
| Grouped-mask MLP plus contrastive fine-tuning | New fit initialized from original pretraining |
| Grouped-mask transformer plus CE | New fit; attention comparison |
| Grouped-mask transformer plus contrastive fine-tuning | New fit; combined candidate |

Total: **36 new fits, nine transformer pretraining checkpoints, 18 original-reference postprocessing evaluations**. Existing checkpoints are not continued for extra training. The transformer pretraining for each family/seed is shared by its two fine-tuning objectives.

Batch A schedules five cases (20 fits); batch B schedules four cases (16 fits). Each uses up to two independent GPU workers and a 9.5-hour application guard. The remote timeout is longer to allow output persistence. A configured cap is not a measured ETA. Runtime guards retain completed stages and explicitly report partial execution; missing fits must never be presented as completed results.

## What the alert rule means

The original one-prototype novelty-only threshold still targets 1% benign calibration rejection. Separately, the full-alert rule allocates 0.5% to novelty and 0.5% to attack confidence `1 - p(Benign)`. It returns UNKNOWN if the novelty score exceeds its threshold, otherwise a known attack if attack confidence exceeds its threshold, otherwise BENIGN. Strict comparisons retain ties.

The empirical calibration union is at most 1%; the test rate is measured rather than guaranteed. Results report unknown precision/recall/F1, known macro-F1, binary malicious recall and total benign alerts separately. Reducing false alarms while missing almost every attack is not an improvement. Both original checkpoints receive the same new rule for a fair comparison.

## Provenance, outputs and team handoff

Inputs are the pinned preparation and the three saved neural output notebooks. Saved preprocessing and all five selected-index hashes are verified. Caches use the saved transform exactly; there is no normalization-roundoff tolerance when importing checkpoints. The original identities remain unchanged.

Each case saves its configuration and source identity, initialization checksum, labeled/dev selection indices, checkpoints, loss histories, prototype file, benign calibration scores/logits, thresholds, full test predictions, a compact embedding sample and metrics. Each batch saves hardware/package information, original cache provenance and per-case logs. The 64-D embedding export remains compatible with Joris's grouping and Julian's feedback work, which can proceed independently using their original checkpoint.

This follow-up is motivated by already inspected core results on the same benchmark. It is not an untouched external confirmation, a claim of an unprecedented algorithm, or a guarantee of better detection. The submitted proposal and core evidence stay intact. See the [research rationale](literature/REVIEW_AND_48H_PLAN.md) and [core results](evidence/FULL_RESULTS.md).

The explanatory walkthrough is intentionally deferred until the experiments finish, as requested. For now the implementation and saved identities are the source of truth.
