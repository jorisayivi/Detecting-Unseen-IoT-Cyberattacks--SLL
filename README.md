# Detecting Unseen IoT Cyberattacks

**Deep Learning course project — Abid Ahmed Reda, Joris Ayivi Togbassa and Julian Saiani**

We are implementing the submitted proposal: learn a traffic representation by reconstructing hidden feature groups, fine-tune it with limited labels, and reject attack families excluded from training. The dataset is CICIoT2023. Execution is through Kaggle; code and experiment planning stay local.

## Start here

| You need | Read |
|---|---|
| Understand the work already done and its connection to the proposal | [Project context](docs/PROJECT_CONTEXT.md) |
| Check submitted jobs and verified evidence | [Run status](docs/RUN_STATUS.md) |
| Work through your own Kaggle CLI account | [Setup](docs/SETUP.md), then [CLI workflow](docs/KAGGLE_CLI.md) |
| Understand the models, run matrix and metrics | [Experiment plan](docs/OVERNIGHT.md) |
| Choose parallel work | [Team handoff](docs/TEAM_HANDOFF.md) and [optional discovery/adaptation component](docs/DISCOVERY_AND_ADAPTATION_HANDOFF.md) |
| Know what happens after the first results | [Next steps](docs/NEXT_STEPS.md) |
| Edit the detector contribution in Overleaf | [CVPR report source and integration instructions](report/README.md) |
| Review the original scope or background | [Submitted proposal](docs/proposal/proposal.pdf), [literature review](docs/literature/REVIEW_AND_48H_PLAN.md), [visual guide](docs/visuals/project_walkthrough.pdf) |

Codex and other coding assistants should read [AGENTS.md](AGENTS.md) and the project context before editing or submitting jobs.

## Current state

**The final extension is complete and verified:** 36 new fits, nine new pretraining checkpoints and 18 postprocessed original-model references. Both saved Kaggle jobs are COMPLETE. Attention and contrastive learning do not consistently improve unfamiliar-attack recall. Full-alert calibration cuts benign alerts to about 1%, with a substantial cost in unseen Recon/Web detection. Read the [complete extension results](docs/evidence/EXTENSION_RESULTS.md) and [two-page visual PDF](docs/evidence/figures/extension_results.pdf). The original core below is unchanged.

**The entire declared core study is complete: 105/105 evaluated fits and 33/33 SSL pretraining checkpoints.** This includes 96 neural fits, nine Isolation Forest fits, three seeds, three unseen families, all label budgets, masking ablations and four neural novelty scores. All five saved training jobs are COMPLETE. Stage success markers, training source/configuration, cache lineage and exact evaluation populations have been verified.

Read the [complete results and interpretation](docs/evidence/FULL_RESULTS.md), [main overview PDF](docs/evidence/figures/full_study_overview.pdf), and [metric definitions](docs/evidence/METRICS_AND_NEXT_METHOD.md). There are **37 passing synthetic/integrity tests** including the extension, separate from real benchmark performance.

The prepared data remains **`redaabid/iot-prepare-cli/1`**, with **14,830,486 retained unique records and 37 features** derived from 46,649,056 source rows. The known-training pool is capped at two million per holdout; eligible test rows are evaluated in full.

Results are mixed: group masking improves low-label AUROC on Recon and Web, but does not consistently improve the proposal's primary unfamiliar-attack recall at the benign false-positive target. Semantic groups have no demonstrated decisive advantage over shuffled groups. Full-system benign alert rates remain too high. These are reportable findings, not evidence of universal superiority or deployment readiness.

There is enough verified evidence to write the five-page report and video. The approved core and extension matrices are finished: 141 distinct fitted models and 42 pretraining checkpoints in total. The 18 reused references are not additional fits. Discovery/analyst-feedback remains a separate team component. Do not resubmit completed core experiments. See the dated [run snapshot](docs/RUN_STATUS.md), [extension protocol](docs/EXTENSION.md) and [next steps](docs/NEXT_STEPS.md).

## What the GPU experiment does

| Method | Pretraining | Fine-tuning |
|---|---|---|
| Supervised MLP | None | Known-family labels |
| Random-mask SSL | Reconstruct hidden individual features | Same known-family labels |
| Group-mask SSL | Reconstruct hidden traffic-feature groups | Same known-family labels |

Each method uses nested 1%, 10% and 100% label budgets. The encoder has widths 256, 128 and a 64-dimensional embedding. Known-family prototypes provide novelty scores. Thresholds are calibrated using benign calibration records before testing. Isolation Forest is an independent CPU baseline, not an input to the neural model.

In the first chunk, the entire Recon family is excluded from preprocessing fitting, unlabeled pretraining, fine-tuning, checkpoint selection, prototype fitting and calibration. It appears only in the withheld test population. The output is benign, a known attack family or an unfamiliar pattern; the nearest known class is context, not an automatic name for a new attack.

The full predeclared study spans Recon/Web/Mirai, seeds 17/29/43, label scarcity, masking controls and detector variants: **33 pretraining checkpoints, 96 evaluated neural fits and nine Isolation Forest fits**. Planned counts are not completed results.

## Working together

The core implementation and its first jobs are already in place. A useful optional complement for Joris and Julian is to group unfamiliar alerts, select examples for analyst review, and learn a confirmed new family from a few labels. It is **a recommendation to discuss**, not an assigned or implemented requirement. They may choose another coherent contribution and should document its interface and evaluation separately from the core benchmark.

Each member uses their own GitHub identity and Kaggle login, with jobs under their own Kaggle username. The data/model owner grants view access to private inputs once; shared input access does not require sharing account credentials. The [handoff](docs/TEAM_HANDOFF.md) explains how to start independently.

## Repository map

```text
AGENTS.md       Entry point for coding assistants
configs/        Dataset identity, feature groups and experiment plans
iotids/         Preprocessing, encoder, masking and novelty detection
scripts/        Download, prepare, cache, train, evaluate and collect
tools/          Kaggle job/notebook builders and verified submission handoff
notebooks/      Self-contained Kaggle entry points
tests/          Synthetic integrity and end-to-end training checks
docs/           Context, execution, optional work, literature and deliverables
```

Completed core jobs embed source commit `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`; completed extension jobs embed `1768edef9b3ad5384a6d5b186dab910831a2267f`. Repository updates do not change those saved copies. Resume them with their original code/configuration; see [project context](docs/PROJECT_CONTEXT.md). Data, environments, checkpoints and credentials stay outside Git.
