# Experiment ownership and research handoff

The latest team direction gives Joris Ayivi Togbassa (`jorisayivi`) and Julian Saiani a complementary discovery-and-feedback component: group unfamiliar alerts, select examples for analyst review, and learn a confirmed new family from a few labels. Both have their own Kaggle GPU access; Julian's username is pending. Use [DISCOVERY_AND_ADAPTATION_HANDOFF.md](DISCOVERY_AND_ADAPTATION_HANDOFF.md) for their current task. It supersedes the alternative contrastive-training assignment. The older core-only allocation below remains a scheduling reference rather than a final assignment. No collaborator has been contacted, invited or had jobs submitted automatically.

## What is running

The authenticated CLI submitted a fresh CPU preparation as `redaabid/iot-prepare-cli/1`. The local controller verifies the complete saved feature and metadata arrays before submitting `redaabid/iot-main-recon-s17`. It does not schedule the rest of the study. Read `artifacts/kaggle_control/pipeline_state.json` in Abid's workspace for current progress. Keep that laptop awake and online until the handoff completes. After submission, the remote GPU job runs independently.

The previous browser preparation receipts describe 46,649,056 raw rows and 14,830,486 retained unique, family-consistent records, but the saved version lacks `features.npy`; it is not a valid training input. Use the new prepared version only after integrity verification. All team members must use the same complete prepared version.

## Main experiment

The first chunk holds out the complete Recon family, including during unlabeled pretraining, preprocessing fitting and calibration. The model sees other known families and Benign during development. At test time it must classify known traffic and reject unfamiliar Recon examples.

| Model | Training | Purpose |
|---|---|---|
| Supervised MLP | Known labels, no reconstruction pretraining | Establish whether SSL adds value |
| Random-mask SSL | Reconstruct hidden individual features, then fine-tune | Establish a standard masked-pretraining control |
| Group-mask SSL | Reconstruct hidden traffic-feature groups, then fine-tune | Test the project's proposed extension |

All three use the same compact encoder. Fine-tuning uses nested 1%, 10% and 100% labeled subsets; the eligible unlabeled pool stays fixed. This produces nine evaluated neural fits for one held-out family and seed. Prototype distance provides novelty scores. One/three prototypes, maximum-softmax and fixed-temperature energy are evaluated from each trained model without retraining the encoder.

## Proposed ownership

| Owner | GPU jobs | CPU jobs | Analysis and deliverable |
|---|---|---|---|
| Abid | `iot-main-recon-s17`, `s29`, `s43` | `iot-baseline-recon` | Preparation audit, main comparison, integration and execution records |
| Joris | `iot-ablations-recon-s17`, `s29`, `s43` | None required | Mechanism tests for semantic masking; ablation plot and interpretation |
| Julian | `iot-main-web-s17`, `s29`, `s43`; `iot-main-mirai-s17`, `s29`, `s43` | `iot-baseline-web`, `iot-baseline-mirai` | Generalization across held-out families; detector comparison and per-attack analysis |

The scope totals 81 main neural fits, 15 ablation neural fits and nine Isolation Forest fits: 105 evaluated fits. Planned counts are not completed results. This allocation gives Julian more fine-tuning runs; Joris's ablations require 15 separate pretraining checkpoints. Rebalance ownership after measuring the first chunk rather than duplicating jobs.

## Research task for Joris

Research question: does masking meaningful traffic groups improve unseen-family detection beyond ordinary random masking, and what explains any difference?

At 10% labels, Recon held out, run the existing ablation job once for each seed 17, 29 and 43. Each job trains five models:

1. Random masking at 15%.
2. Group masking at 15%.
3. Random masking at 50%.
4. Group masking at 50%.
5. Shuffled feature groups at 30%, preserving group sizes.

The main Recon runs already supply the 30% random and group controls at matching seeds. Reuse them instead of rerunning those controls.

Plot unseen-family recall and known-family macro-F1 against masking rate, and compare meaningful groups with shuffled groups. Report actual test benign false-positive rates beside recall. At 30%, per-row hidden counts are matched but per-feature masking probabilities can differ, so a gain alone does not prove a semantic cause. The 50% control and shuffled-group experiment help investigate this. Include the measured per-feature masking rates if interpreting the mechanism.

The research contribution is this controlled security application and empirical study. Do not claim that masked self-supervision itself was invented here. A negative result is useful if controls and interpretation are sound.

## Generalization task for Julian

Repeat the same main comparison with Web, then Mirai completely withheld. Keep code, data version, split hashes, training cap, label subsets, epochs and thresholds fixed. These are additional held-out-family tests, not independent external datasets.

Compare the prototype scores with maximum-softmax and energy, using scores already saved by each fit. Report all predeclared detector variants rather than selecting the test winner and presenting it as a tuned method. Inspect failures by original attack type and the effect of one versus three prototypes. A nearest known prototype is explanatory context; it is not proof of an unknown attack's identity.

## Run through the CLI

Use each person's legitimate Kaggle account. The prepared notebook owner must grant access to the private input before another account can attach it. From the repository root, install the isolated CLI following [KAGGLE_CLI.md](KAGGLE_CLI.md), then authenticate and generate local submission folders:

```powershell
& .\.tools\kaggle-cli\Scripts\kaggle.exe auth login
python tools/build_kaggle_jobs.py --username YOUR_KAGGLE_USERNAME --prepared-source redaabid/iot-prepare-cli/1
```

Example for Joris's first assigned job:

```powershell
& .\.tools\kaggle-cli\Scripts\kaggle.exe kernels push -p artifacts/kaggle_jobs/iot-ablations-recon-s17 --accelerator NvidiaTeslaT4 --timeout 39600
```

Example for Julian's first assigned job:

```powershell
& .\.tools\kaggle-cli\Scripts\kaggle.exe kernels push -p artifacts/kaggle_jobs/iot-main-web-s17 --accelerator NvidiaTeslaT4 --timeout 39600
```

Start the next chunk after reviewing the first real runtime, memory use and saved completion status. Coordinate notebook URLs and seed ownership in one shared table. Do not submit every generated folder: the generator includes work assigned to the other members.

## Definition of a successful project

- Demonstrate a strict unseen-family experiment with duplicate-disjoint splits and known-training-only transformations.
- Compare the three neural methods and Isolation Forest fairly, including low-label conditions.
- Measure unknown AUROC, unseen recall at a threshold calibrated to a 1% benign rejection target, actual test benign rejection and total-alert false-positive rates, and known-family macro-F1.
- Show uncertainty across the three seeds and limitations across the three held-out families.
- Explain the ablations and failures. Better recall is persuasive only alongside acceptable observed false alarms and retained known-class performance.
- Produce traceable checkpoints, predictions, logs, a five-page CVPR report and a video explaining the same evidence. No benchmark score is established merely by a completed preparation or a successful unit test.
