# Project instructions for coding assistants

Read `README.md`, `docs/PROJECT_CONTEXT.md`, `docs/RUN_STATUS.md` and the user's current request before changing code. This is a three-person Deep Learning course project, with a submitted proposal in `docs/proposal/`. Preserve its core scope and the original proposal files.

## Current workflow

- Kaggle is the execution platform. Use the official CLI with the current member's account, or the self-contained notebooks.
- Preparation is complete at `redaabid/iot-prepare-cli/1`; verify private input access before submitting dependent jobs. Do not download or prepare the full corpus again by default.
- The status document is a dated snapshot. Query live job status before submitting duplicates or claiming results.
- The first neural and CPU baseline jobs completed with 12 verified real fits. Read `docs/evidence/` before claiming results. Only these two jobs were automated; 93 planned fits remain unsubmitted.
- Running jobs embed commit `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`. Changing this checkout does not change them. Existing checkpoint identity checks must not be bypassed to resume with changed code.
- The local CPU-to-GPU handoff has finished. Submitted remote jobs do not require the laptop to stay on. Inspecting/submitting further jobs does require a connected local terminal.

## Scientific boundaries

- Withhold the chosen family from every core fitting/selection stage, including unlabeled pretraining and normalization.
- Fit transforms on eligible known training records only. Keep fixed feature-hash partitions, shared training pools and nested labeled subsets across methods.
- Do not tune using withheld test scores. Main detector: one known-family prototype; three prototypes, softmax and energy are reported controls.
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

Validate generated notebook syntax/schema and job metadata before submission. Do not install a different GPU PyTorch build into a working Kaggle image merely to match a local environment.

Final deliverables: five-page CVPR-format report excluding references, implemented code and a results video. The submitted one-page proposal remains unchanged. Every reported number should trace to a completed run and its saved metadata. See `docs/NEXT_STEPS.md` for the evidence-to-report checklist.
