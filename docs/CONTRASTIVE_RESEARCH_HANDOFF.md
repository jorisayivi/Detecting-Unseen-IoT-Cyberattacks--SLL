# Parallel research task: group-aware contrastive pretraining

Status: retained as an optional alternative. The team's subsequent request for a complementary system component is addressed by [DISCOVERY_AND_ADAPTATION_HANDOFF.md](DISCOVERY_AND_ADAPTATION_HANDOFF.md); use that newer assignment for Joris and Julian.

Possible contributors: Joris Ayivi Togbassa (`jorisayivi`) and Julian Saiani (Kaggle username pending). This is an optional alternative idea, not an assigned task. Abid maintains the core reconstruction-based study. This document specifies a separate extension for the colleagues to implement. The extension is not implemented or submitted by the existing Kaggle launcher.

## Question and motivation

Does teaching a traffic encoder to recognize two altered views of the same record produce representations that detect unfamiliar attacks better? Within that approach, does corrupting meaningful traffic-feature groups improve on corrupting unrelated individual features?

The core project reconstructs hidden inputs. This extension learns similarity directly. The encoder, known-family classifier, prototype rejection and strict unseen-family protocol stay the same.

The literature starting point is [SCARF, ICLR 2022](https://research.google/pubs/scarf-self-supervised-contrastive-learning-using-random-feature-corruption/), with the [paper and algorithm](https://openreview.net/pdf?id=CuV_qYkmKb3). SCARF creates corrupted tabular views through random feature replacement and contrastive pretraining. Our matched-count grouping, missing-value handling and loss specification below are an adaptation, so call the baseline SCARF-inspired rather than an exact reproduction. The proposed research contribution is the traffic-group extension and its controlled unseen-attack evaluation; global novelty has not been established.

## Two implementations to develop together

| Owner | Arm | Implementation |
|---|---|---|
| Joris | `contrastive_random` | Random individual-feature replacement, shared contrastive loss and projection head |
| Julian | `contrastive_grouped` | Whole traffic-group replacement using the same loss, encoder and donor-sampling rules |

Work on a shared `research/contrastive-ssl` branch. Agree on the shared implementation before either launches long runs. Joris can build the loss and random-corruption path while Julian builds the group-corruption path and integration checks. These are two arms of one study, not two unrelated projects.

## Freeze the comparison

- Prepared input: the verified complete version `redaabid/iot-prepare-cli/1`, after the core controller approves it. The older browser output lacks the feature matrix and is not a valid input.
- First held-out family: Recon, excluded from every training and development stage, including unlabeled pretraining and donor sampling.
- Same train/development/calibration/test indices, same eligible known-training cap of 2,000,000 and same preprocessing as the core cache.
- Fine-tune with the same nested 10% labeled subset used by the core experiment.
- Start with seed 17; then repeat both arms with seeds 29 and 43. Two arms times three seeds gives six additional evaluated fits, outside the original 105-fit study.
- Same encoder dimensions 256, 128, 64, dropout 0.1, known-family classification head and existing fine-tuning/early-stopping rules.
- Proposed initial contrastive settings: 30 maximum pretraining epochs, batch size 1024, AdamW with learning rate 0.001 and weight decay 0.0001, fixed temperature 0.2. Keep them identical between the two arms. These are starting settings, not validated optimal values.
- Use the existing fine-tuning settings and batch size. Record actual epochs, optimizer updates, runtime and memory.

A comparison between the two contrastive arms tests grouping under one fixed objective. Comparison with the core reconstruction results is exploratory if pretraining batch size and update counts differ. A causal claim about loss choice would require a reconstruction control with matched training settings; do not silently attribute every cross-objective difference to the objective.

## Construct two views

For each known-training record, the first view is its original transformed feature vector. The second view replaces selected values with donor values from the same eligible known-training pool.

Use the existing `MaskPolicy` to select which features are replaced, with fraction 0.5 and the same seed in both arms. The random arm uses `independent_mask`; the group arm uses `grouped_mask`. This matches the per-example count draws. At fraction 0.5, the group catalogue also gives each column a marginal replacement probability of 0.5 in expectation, helping reduce a confound present at 0.3. Save both theoretical and realized replacement frequencies.

For both arms, independently sample donor rows per selected feature from the eligible training pool. Only the selected-feature pattern changes between arms; do not add a different donor-coherence rule to the group arm. Copy the donor's transformed value and its natural missingness indicator together. The encoder receives the altered values and natural missingness, with the artificial mask indicator set to zero. Do not pass the replacement mask to `TrafficModel.encode`, because that would zero the replaced values instead of encoding them.

All replacements stay in the original feature's units and vocabulary. Never use test/calibration records, withheld-family records, labels or source-file identities to generate a view. No CSV feature extraction should be repeated by the colleagues; use the shared prepared input and known-only cache.

These synthetic views are not guaranteed to be physically valid network traffic or attack-label preserving. Strong corruption could erase security-relevant evidence. This is a hypothesis to test and a limitation to discuss, not an established invariance.

## Contrastive objective and checkpoint selection

Use the 64-dimensional encoder embedding followed by a temporary projection MLP, 64 to 128 to 64, with ReLU between its layers. Normalize the projected vectors and use a numerically stable symmetric NT-Xent loss over the two views: the two views of one record form a positive pair; other records in the batch supply negatives; exclude self-similarity from the denominator. Never use attack labels in this pretraining loss.

Choose the pretraining checkpoint with known-development contrastive loss using fixed development records, corruption draws and batch composition. Do not select it using Recon test detection scores. Record the exact loss formula and reduction convention in the report because SCARF-inspired implementations can differ.

After pretraining, discard the projection head, retain the encoder, and reuse the core supervised fine-tuning, prototype fitting, benign-only threshold calibration and evaluation. Do not replace the main detector or tune thresholds on withheld attacks. The deployed embedding is the encoder output, not the projection output.

## Reuse these repository components

- `iotids/data.py`: frozen preprocessing and nested labeled subsets.
- `scripts/cache_holdout.py`: known-only holdout cache.
- `iotids/model.py`: `TrafficModel` and matched-count `MaskPolicy`.
- `scripts/train.py`: fine-tuning, checkpoint identity, model selection and evaluation.
- `iotids/detection.py`: prototypes, calibration and metrics.

Add the extension in a separate module/entry point and separate output namespace, for example `runs/contrastive_v1/`. Record hashes for every new loss/augmentation source file in experiment identity. Do not modify the frozen core code while its jobs are running, weaken checkpoint/cache checks, or have the existing collector mistake new methods for the original 105 fits. Save an explicit extension experiment manifest and aggregate it separately before integrating tables.

## Checks before long GPU runs

Check that positive-pair indices are correct and self-pairs are excluded; the loss is finite and gradients reach the encoder; group masks respect groups; per-example corruption counts match between arms; donor values/missingness come only from eligible known training; and an encoder can be restored and evaluated by the existing detector path. Test constant/duplicate-heavy batches without NaNs. Log the effective number of negatives and the replacement distribution.

First complete a short pilot on both paths with the same pilot population. Then run the full declared pool. Keep pilot metrics separate from final results. Use each person's own authenticated Kaggle account. Access to the private prepared input must be granted before either account can attach it; no collaborator invitation or job submission has been performed on their behalf.

## Results to return

For each method and seed, return its notebook URL, source commit, data/cache identity, checkpoints, training curves, metrics and logs. Report unknown AUROC, unseen Recon recall at the threshold calibrated to a 1% benign rejection target, observed test benign rejection and total-alert false-positive rates, and known-family macro-F1. Use the existing one/three-prototype, softmax and energy scores consistently.

Make one comparison table across supervised, random-mask reconstruction, group-mask reconstruction, random-corruption contrastive and group-corruption contrastive methods at 10% labels. Report mean and variability across seeds, plus actual runtime. A small embedding visualization can explain the representation, but it does not replace quantitative detection results. A convincing negative result is acceptable.

## Work available immediately

Joris and Julian can read the SCARF algorithm, agree on the shared loss/augmentation interface, implement and test both paths using synthetic fixtures, and review the cache exclusions while the complete prepared input is being rebuilt. They can begin GPU pilots once the shared input passes verification. The core experiment does not wait for this extension.
