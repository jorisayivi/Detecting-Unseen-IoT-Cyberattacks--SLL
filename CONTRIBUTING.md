# Working on the project

Use your own GitHub account and commit identity. Fork the repository or create a branch, make a focused change, run the relevant checks and open a pull request explaining what changed and how you checked it.

```bash
git switch -c your-name/short-description
python -m unittest discover -s tests -v
git add path/to/changed/files
git commit -m "Describe the change"
git push -u origin your-name/short-description
```

For a first look, read the root README, the visual walkthrough and `docs/RUN_STATUS.md`. Check the existing jobs before launching more training.

## Experiments

- Keep the reserved family out of every fitting or selection step, including preprocessing and SSL.
- Keep labeled record IDs identical across methods within a holdout/seed/budget.
- Preserve the fixed test partitions. Do not tune settings after reading reserved-family test scores and then call the same scores an untouched evaluation.
- Use a new `IOT_RUN_ROOT` for changed code or settings. Submitted jobs use a frozen code snapshot; do not edit that snapshot.
- Record run IDs, source revision, settings, class counts, stopping epochs and failures. Do not replace missing results with estimates.
- Keep raw data, environments and checkpoints outside Git. Share compact result tables and plots only after checking their provenance.

## Writing and figures

State what the data actually establish. Use measured counts rather than the initial capacity scan. Distinguish synthetic test fixtures from benchmark results, calibration rejection from total alerts, and hash-disjoint evaluation from independent captures.

The one-page proposal defines the core scope. The final report has a five-page body in the CVPR template, excluding references. The working visual PDF explains the approach; update the results presentation only when real experiments have completed.
