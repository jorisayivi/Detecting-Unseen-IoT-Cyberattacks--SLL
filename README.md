# Detecting Unseen IoT Cyberattacks

**Group-masked self-supervised learning on CICIoT2023**

Deep Learning course project by **Abid Ahmed Reda, Joris Ayivi Togbassa and Julian Saiani**.

We study whether learning relationships between groups of network-traffic features helps a model recognize attack families it has never trained on. The model first reconstructs missing traffic features without using attack labels, then learns to classify familiar traffic from a limited labeled subset. A distance-based detector flags records that do not fit any familiar class.

The output is **benign**, a **known attack family**, or an **unknown suspicious pattern**. A rejected record is not automatically assigned a new attack name. Its nearest familiar class is context for investigation.

## Start here

- **Kaggle migration:** [step-by-step guide](docs/KAGGLE.md), [terminal submission](docs/KAGGLE_CLI.md) and [ready-to-import notebooks](notebooks/). Start with CPU preparation, then GPU T4 x2 training.
- **Team responsibilities:** [experiment ownership and research handoff](docs/TEAM_HANDOFF.md), including the masking ablations and held-out-family generalization tests.
- **Complementary team component:** [unfamiliar-pattern discovery and analyst feedback](docs/DISCOVERY_AND_ADAPTATION_HANDOFF.md) for Joris and Julian. This specified implementation task extends the detector with alert grouping and few-shot adaptation.
- [Visual walkthrough, 20 pages](docs/visuals/project_walkthrough.pdf): the problem, diagrams, model, experiments, evaluation and video outline.
- [Current run status](docs/RUN_STATUS.md): the jobs already submitted on Ruche and how to inspect them.
- [Setup](docs/SETUP.md): environment, data acquisition, preparation and tests.
- [Overnight study](docs/OVERNIGHT.md): experiment counts, resource settings, outputs and interpretation rules.
- [Literature review](docs/literature/REVIEW_AND_48H_PLAN.md), [reading matrix](docs/literature/reading_matrix.csv) and [BibTeX](docs/literature/references.bib).
- [Accepted one-page proposal](docs/proposal/proposal.pdf).

**Status on 17 December 2026:** the pipeline is implemented and 19 local tests pass, including synthetic training of all five model paths and a nine-fit Kaggle-launcher chunk. Dataset acquisition, the bounded schema audit and the V100 GPU diagnostic passed on Ruche before access became unavailable. The original overnight study was submitted, but its completion has not been verified. There are no benchmark scores to report at this stage. Check [run status](docs/RUN_STATUS.md) before launching more jobs.

Ruche access subsequently became unavailable following a security incident reported to the team. The Kaggle migration preserves the original experiment matrix and dataset protocol. Its actual GPU execution and results are still pending.

## Research question and contribution

**Does hiding related traffic features together improve detection of unseen attack families, particularly when training labels are scarce?**

Randomly hiding individual columns can leave correlated measurements visible, making reconstruction easy. Hiding a whole group may force the encoder to learn relationships between different aspects of traffic. It can also remove too much information, so improvement is a hypothesis to test.

Our contribution is a traffic-specific masking design and a controlled evaluation:

1. Compare meaningful traffic groups with random feature masks using the same per-example hidden-feature counts.
2. Compare against shuffled groups with the same group sizes.
3. Test 1%, 10% and 100% labeled training subsets, three held-out families and three seeds.
4. Test mask strength and prototype count to understand where any gain comes from.

Masked tabular learning and prototype-based rejection already exist. We build on that work rather than claiming a new general-purpose algorithm; the [review](docs/literature/REVIEW_AND_48H_PLAN.md) explains the relationship to VIME, SubTab and earlier intrusion detectors.

## Method

```mermaid
flowchart LR
    A[Known training traffic] --> B[Mask traffic features]
    B --> C[MLP encoder and reconstruction decoder]
    C --> D[Pretrained encoder]
    D --> E[Fine-tune with limited known labels]
    E --> F[Classifier and training-derived prototypes]
    G[New traffic] --> F
    F --> H[Benign / known attack / unknown pattern]
```

- **Encoder:** MLP with widths 256 and 128, followed by a 64-dimensional embedding; LayerNorm and dropout.
- **Pretraining:** reconstruct only hidden, observed features. Use separate losses for continuous measurements, bounded indicators and categorical protocol values.
- **Fine-tuning:** train the encoder and known-family classifier on nested labeled subsets shared across methods.
- **Novelty score:** distance to the nearest known-family prototype, fitted on labeled training embeddings. One prototype per class is the main detector; three prototypes, softmax confidence and energy are controls.
- **Threshold:** the conservative 99th percentile of benign calibration scores, frozen before test evaluation.

The internal method name `independent_mask` refers to the random-feature control. It samples a uniformly random subset conditional on the same hidden-feature count as grouped masking; it is not independent Bernoulli masking.

## Dataset and evaluation boundary

We use the [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) CSV corpus from a [pinned public mirror](https://huggingface.co/datasets/bencorn/CIC-IoT-2023/tree/dac6afc7c1f6242202abf6059932e4c4d166e662/CSV/CSV): **309 files, 8,919,841,668 bytes**. The manifest records file identities and the immutable revision.

This copy has 39 numeric columns and derives labels from attack folders. Excluding `IAT` and `Number` leaves **37 features** in five groups: size statistics, protocol indicators, TCP flags/counts, traffic rate and IP header TTL. `Weight` is absent. Aggregated indicators can be fractional and are not rounded into hard binary values.

Preparation collapses duplicate retained vectors within a family and quarantines vectors with conflicting family labels. Fixed feature-hash partitions allocate approximately 60% training, 10% development, 10% calibration and 20% test. Preprocessing statistics are fitted only on eligible known training records.

Each experiment withholds **Recon**, **Web** or **Mirai** completely from preprocessing fitting, pretraining, fine-tuning, model selection, prototypes and threshold calibration. Only the withheld family's test partition is evaluated. Hash-disjoint partitions prevent identical vectors crossing splits; they do not establish independent-device, independent-capture or live-network generalization.

The training pool is capped at two million eligible known records per holdout, retaining rare families. All eligible deduplicated test records are evaluated. Label fractions refer to this training pool. Benchmark labels also construct the pools and provide development/calibration sets, so this is not an estimate of total annotation cost.

## Experiments

| Comparison | Setting |
|---|---|
| Neural methods | Supervised MLP, random-feature masked pretraining, traffic-group masked pretraining |
| Non-neural baseline | Isolation Forest |
| Reserved families | Recon, Web, Mirai, each in a separate experiment |
| Labeled fractions | 1%, 10%, 100%; nested within each seed |
| Seeds | 17, 29, 43 |
| Extra controls | Shuffled groups; 15%, 30%, 50% masks; one/three prototypes; softmax and energy |

The complete study schedules **33 pretraining checkpoints, 96 neural fits and nine Isolation Forest fits**. Main SSL pipelines reuse their pretrained encoder across label budgets; each fine-tuning run starts from that encoder independently. The small GPU pilot is excluded from study results.

We report held-out-family recall at the benign-calibrated threshold, achieved benign rejection FPR, total benign alert FPR, unknown-versus-known AUROC and average precision, known-family macro-F1 before/after rejection, and variation across seeds. A 1% calibration rejection target does not guarantee a 1% total test alert rate. Completed runs, missing runs and actual data counts must be checked before interpreting averages.

## Run the code

For a Python 3.11 environment with the project dependencies and PyTorch installed:

```bash
python -m unittest discover -s tests -v
python scripts/make_overnight_plan.py
```

Tests generate synthetic data; they do not download the corpus or require a GPU. They cover data exclusion, conflicting duplicates, train-only preprocessing, nested label subsets, masking, reconstruction, checkpoint reuse, calibration and result collection.

For full setup and training, follow [SETUP.md](docs/SETUP.md) and [OVERNIGHT.md](docs/OVERNIGHT.md). **The first Ruche study is already submitted.** Do not launch it again; use [RUN_STATUS.md](docs/RUN_STATUS.md) to monitor the existing jobs. The launcher freezes a code snapshot so changes to this repository do not alter jobs already submitted.

## Repository layout

```text
configs/       Dataset manifest, feature groups and experiment plans
iotids/        Preprocessing, encoder/decoder, masks and novelty detectors
scripts/       Acquisition, preparation, caching, training and result collection
hpc/           Ruche environment setup and Slurm submission scripts
tests/         Synthetic integrity and end-to-end training checks
docs/          Setup, run status, literature, proposal and visual guide
notebooks/     Kaggle CPU preparation, GPU training, baselines and result merging
```

Raw data, environments, checkpoints and experiment outputs stay outside Git. The study output includes code/package identities, selected records, histories, checkpoints, calibration scores, full test predictions, sampled embeddings, per-run metrics and aggregate plots.

## Working as a team

Suggested ownership for the next stage:

- **Abid:** Ruche execution, data audit, encoder/masking implementation and compute logs.
- **Joris:** baselines, calibration, metrics and confusion matrices.
- **Julian:** ablations, figures, failure analysis and video assembly.

All three review the conclusions and final report. See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch workflow and experiment rules. The final deliverables are the accepted proposal, a results video, and a five-page CVPR-format report plus code. The visual walkthrough is a working explanation, not the final results report.
