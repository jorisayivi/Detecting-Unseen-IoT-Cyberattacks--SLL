# Working together

Read [project context](docs/PROJECT_CONTEXT.md), [run status](docs/RUN_STATUS.md) and the original [proposal](docs/proposal/proposal.pdf). If using a coding assistant, start with [AGENTS.md](AGENTS.md).

Use your own GitHub identity and a focused branch or fork. Keep existing history and open a PR explaining the behavior, connection to the project and validation. Suggested parallel work is optional; agree on the contribution and interface before long runs.

```bash
git switch -c your-name/short-description
python -m unittest discover -s tests -v
git add path/to/changed/files
git commit -m "Describe the change"
git push -u origin your-name/short-description
```

Run relevant tests for code changes. Documentation-only changes normally need link/consistency checks. The test corpus is synthetic; do not present fixture metrics as benchmark performance.

For experiments: use your own authenticated Kaggle account, private shared inputs and a fresh job/output namespace for changed source or settings. Check live status before duplicating jobs. Preserve known-only fitting, frozen test partitions, paired label subsets and checkpoint identities. Resume a submitted run only with its original source pin and configuration.

Return actual data counts, source/cache identities, stopping epochs, runtime, failures and saved metrics. Never invent missing results or select a method using test scores and report that selection as an untouched evaluation. Optional reviewed-label adaptation must have a separate future-query set.

Keep credentials, data, environments and checkpoints out of Git. Publish compact result tables/figures with provenance. Share proposed instructions with the team; do not send messages or change collaborators/visibility on someone else's behalf without explicit authorization.

Final artifacts are the five-page CVPR-format report excluding references, code and results video. Each member reviews the conclusions and understands both the representation and its evaluation.
