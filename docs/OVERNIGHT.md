# Experiment plan and result interpretation

This platform-independent plan is executed as separate Kaggle jobs. The filename is retained for existing links; finishing every experiment in one night is not guaranteed. Read [current status](RUN_STATUS.md) before submitting anything and use [the CLI workflow](KAGGLE_CLI.md).

## Core study from the proposal

| Dimension | Values |
|---|---|
| Held-out family | Recon, Web, Mirai, separately |
| Seeds | 17, 29, 43 |
| Labels | Nested 1%, 10%, 100% of the same eligible known-training pool |
| Neural methods | Supervised MLP; random-mask SSL; semantic-group SSL |
| CPU baseline | Isolation Forest, once per holdout/seed |
| Encoder | 256, 128, then 64-dimensional embedding; LayerNorm, dropout 0.1 |
| Training cap | Up to 2,000,000 known records, preserving rare families |
| Test cap | None; all eligible deduplicated test records |
| Maximum epochs | 30 pretraining, 60 fine-tuning, early-stopping patience seven |
| Main novelty score | One prototype per known family |
| Scoring controls | Three prototypes, softmax confidence, energy at fixed temperature one |

Per main holdout/seed chunk, two pretraining checkpoints support six fine-tuned fits; three supervised fits complete nine neural results. The nine main chunks contain 81 neural fits and 18 pretraining checkpoints. Three CPU chunks contain nine Isolation Forest fits.

## Masking controls

On Recon at 10% labels, for every seed: random/group masks at 15% and 50%, plus shuffled groups at 30%. The main runs supply the 30% random/group controls. This adds 15 pretraining checkpoints and 15 neural fits. Total: **33 pretrains, 96 neural fits, nine CPU fits = 105 evaluated fits**. The GPU pilot is excluded.

The random control uses identical per-example hidden-count draws, not Bernoulli masking. At 30%, per-feature hiding probabilities differ; at 50%, marginal probabilities match in expectation. Save realized mask coverage and interpret group effects cautiously.

## Jobs and time budgets

`tools/build_kaggle_jobs.py` creates private job folders but submits nothing. A GPU main chunk uses two independent workers and a nine-hour scheduling budget. Submitted remote timeout is eleven hours. CPU baseline chunks have three 2.5-hour per-seed scheduling budgets plus caching/collection overhead. A budget is a stop mechanism, not an ETA or a promise that all fits finish.

The scheduler preserves completed stages when its budget ends; an interrupted stage restarts on continuation. Inspect the actual source pin, saved `session_summary.json`, missing fits, logs and identity files. Run status COMPLETE can coexist with a partial application summary. Do not call missing runs zero scores or include pilot/fixture metrics in final comparisons.

## Outputs and metrics

Each neural fit saves identities/configuration, selected label IDs, checkpoint, histories, prototypes, calibration scores, test predictions, sampled embeddings and metrics. Cache provenance includes train-only transforms and selected index hashes. Runtime/package/device evidence is saved separately. Arrays/checkpoints stay outside Git; compact verified results can be shared with provenance.

Report unknown-versus-known AUROC and average precision with unknown prevalence; unknown recall at the frozen benign-calibrated threshold; achieved test benign rejection FPR; total benign alert FPR; known-family macro-F1 before/after rejection; and seed variability. One-prototype results are primary. Report other detectors as controls, not a test-selected winner.

The threshold targets 1% rejection on benign calibration traffic. It does not guarantee 1% test rejection or 1% total alerts. Nearest-known-family context is not a new attack label. Feature-hash splits do not establish independent captures/devices or real-time deployment accuracy.

## After the first chunk

Check all nine expected fits, learning curves, data counts, finite metrics and saved output. Use measured runtime to allocate remaining holdout/seed chunks across available accounts. Preserve the fixed protocol; rerun failures only after diagnosing them. Merge final compatible outputs through `merge_kaggle_results.py`; verify completion before averaging across seeds. Follow [NEXT_STEPS.md](NEXT_STEPS.md) for the final report/video sequence.
