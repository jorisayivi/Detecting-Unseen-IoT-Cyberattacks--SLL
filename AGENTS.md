# Project instructions for coding assistants

Read `README.md`, `docs/PROJECT_CONTEXT.md`, `docs/RUN_STATUS.md` and the user's current request before changing code. This is a three-person Deep Learning course project, with a submitted proposal in `docs/proposal/`. Preserve its core scope and the original proposal files.

## Current workflow

- The user approved the final contrastive/Transformer extension on 18 December and explicitly requested **no GPU pilots**. See `docs/EXTENSION.md` and `configs/extension_v1.json`. Its 36 new fits, nine new pretrains and 18 original-reference evaluations are COMPLETE and verified in `docs/evidence/EXTENSION_RESULTS.md` and `extension_study.json`, using separate source pins/output namespaces. Do not duplicate jobs, change the completed core, tune against held-out results, or introduce a pilot approval step.

- Kaggle is the execution platform. Use the official CLI with the current member's account, or the self-contained notebooks.
- Preparation is complete at `redaabid/iot-prepare-cli/1`; verify private input access before submitting dependent jobs. Do not download or prepare the full corpus again by default.
- The status document is a dated snapshot. Query live job status before submitting duplicates or claiming results.
- All 105 declared fits and 33 SSL pretraining checkpoints are complete and verified. Read `docs/evidence/FULL_RESULTS.md`, `full_study.json` and `configs/run_registry.json`. Do not duplicate the finished core matrix.
- Completed training jobs embed commit `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`. Changing this checkout does not change them. Existing checkpoint identity checks must not be bypassed to resume with changed code.
- The local CPU-to-GPU handoff has finished. Completion batches schedule every remaining chunk remotely; the laptop does not need to stay on. Fetching results and starting the final collector require a connected terminal.

## Scientific boundaries

- Withhold the chosen family from every core fitting/selection stage, including unlabeled pretraining and normalization.
- Fit transforms on eligible known training records only. Keep fixed feature-hash partitions, shared training pools and nested labeled subsets across methods.
- Do not tune using withheld test scores. Main detector: one known-family prototype; three prototypes, softmax and energy are reported controls.
- The proposal's primary metric is held-out attack recall at the 1% benign calibration target, with achieved test FPR. AUROC is supporting evidence. Do not present a high AUROC as proof that the primary objective was met.
- Report achieved test benign rejection and total-alert FPR separately from the 1% calibration target.
- Synthetic tests, a running job or a prepared dataset are not benchmark performance results. Never fabricate scores or fill missing seeds with estimates.
- Hash-disjoint records do not establish independent devices, captures, chronology or live-network generalization.
- Optional discovery/feedback work is not part of the core zero-shot result. Its reviewed examples and future-query records must be disjoint.

## Collaboration and changes

- Suggested work in `docs/TEAM_HANDOFF.md` is optional. Joris and Julian may propose another relevant contribution; do not treat the recommendation as a mandatory instruction from them.
- Do not invite collaborators, email anyone, change visibility or operate another member's account without their explicit authorization. Existing usernames identify planned owners, not account credentials.
- Use focused branches and the current member's own Git identity. Preserve existing history.
- Keep Kaggle tokens, local environments, raw data, models and predictions out of commits.
- Source of truth is `iotids/`, `scripts/`, `tools/` and `configs/`. Generated notebooks embed a fixed source archive; regenerate through `tools/build_kaggle_notebooks.py` after committing source changes, then validate and commit notebooks separately.
- A changed configuration/source needs a new output namespace. Preserve checkpoint/cache identity checks and record the actual code pin in reports.
- `make_overnight_plan.py` is a platform-independent experiment planner; the filename is retained for compatibility. It does not submit jobs.

## Checks and deliverables

Run `python -m unittest discover -s tests -v` for changes to the data/model/training/execution paths, using a compatible PyTorch environment. Tests are synthetic and require no real corpus or GPU. For documentation-only changes, check links and consistency; do not rerun expensive model tests without a reason.

There are now 37 passing local tests: the original 28 plus nine extension checks, including synthetic end-to-end training, chunked-loss gradients, exact cache import, full-alert calibration and complete-job accounting. The completion builder retains the original `cb37cb5...` source bundle; do not substitute regenerated notebooks with a different training hash midway through the core comparison. Its three batches cover 33 + 54 + 6 fits, exactly the complement of the first 12.

Validate generated notebook syntax/schema and job metadata before submission. Do not install a different GPU PyTorch build into a working Kaggle image merely to match a local environment.

Final deliverables: five-page CVPR-format report excluding references, implemented code and a results video. The submitted one-page proposal remains unchanged. Every reported number should trace to a completed run and its saved metadata. See `docs/NEXT_STEPS.md` for the evidence-to-report checklist.

Metric-reporting update: conventional known-class and unknown-detection metrics are available through `tools/report_standard_metrics.py` and `docs/evidence/first_recon_classic_metrics.json`. Read `docs/evidence/METRICS_AND_NEXT_METHOD.md` before describing performance or originality. The entire 105-fit matrix is verified in `full_study.json`; the first-result records remain dated historical evidence. End-to-end alert calibration is implemented and measured in the completed extension, with a substantial unseen-attack recall cost. Discovery/adaptation remains a separate team component without verified results here.

Aggregation-only exception: Mirai CPU/neural cache identities differ because normalization floats differ by <=4.45e-16. Every selected-index hash and other lineage field matches exactly. Preserve original fingerprints and checkpoint/resume guards. Only `merge_kaggle_results.py --allow-transform-roundoff` may accept this audited case, with <=1e-14 absolute tolerance and a saved audit. Never use this exception to resume training or accept changed populations.
