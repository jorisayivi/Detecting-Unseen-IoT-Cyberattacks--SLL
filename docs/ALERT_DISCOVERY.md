# Alert discovery: grouping unfamiliar alerts

Optional component (owner: Joris), following [the discovery brief](DISCOVERY_AND_ADAPTATION_HANDOFF.md). It does not change the core detector or its 105-fit benchmark, and its numbers are not zero-shot results.

**Status:** implemented, unit-tested on synthetic data (`tests/test_discovery.py`, `test_clustering_compare.py`) and run on the real corpus for Recon, Web and Mirai (seed-17 group-mask checkpoints at 10% labels, Kaggle CPU kernels `jorisayivi/iot-discovery-<family>-grouped-mask-s17-m30-b010`). Saved outputs are in [evidence/discovery/](evidence/discovery/); `summary.json` collects the reported numbers.

| Withheld family | Alerts (held-out) | Groups (held-out majority) | Noise | Capture | Contamination | Explained at B=20 / 50 (random at 50) |
|---|---|---|---|---|---|---|
| Recon | 23,172 (10,555) | 52 (34) | 33.9% | 54.7% | 0.46% | 31.3% / 54.2% (0.26%) |
| Web | 31,471 (143) | 47 (0) | 32.1% | 0.0% | n/a | 0% / 0% (0%) |
| Mirai | 52,532 (47,452) | 60 (49) | 32.8% | 66.8% | 0.02% | 52.1% / 64.5% (0.25%) |

Alert counts cover the discovery half before the 20,000-alert sample; other columns use the sample. Web is a negative case: the detector flags too few Web records for any group to form. These are one-seed results with a simulated analyst, not zero-shot benchmark scores.

## What it does

The core detector outputs `Benign`, a known family, or `Unknown`. This component takes the `Unknown` alerts and groups the ones that look alike, without labels:

1. **Export** (`scripts/export_discovery.py`): reloads a frozen core checkpoint, recomputes every test embedding and checks that the novelty scores match the saved core predictions. It splits test records by a hash of their record ID into a *discovery* half and a disjoint *future-query* half (reserved for the feedback component). It keeps discovery alerts above the frozen threshold and draws a uniform sample of at most 20,000, merging known and withheld test files so the file of origin is lost. Labels go to a separate `evaluation_truth.npz`.
2. **Grouping** (`scripts/cluster_alerts.py`): standardizes embeddings with the detector's own normalization and applies PCA fitted on **known-training** embeddings (90% variance). It then runs HDBSCAN with the fixed settings `min_cluster_size=50`, `min_samples=10`, Euclidean; isolated alerts stay as noise.
3. **Group cards** (`groups.json`): size, novelty-score summary, nearest-known-family context, the five most distinctive features versus known training traffic (real units) and example record IDs.
4. **Review list** (`review_list.json`): what to show an analyst first. Groups are taken round-robin by size × median novelty, the medoid first, then diverse examples, then noise by score. Any budget of 5, 20 or 50 is a prefix of this list.
5. **Evaluation** (`evaluation.json`, written last): labels are read only after steps 2–4 are saved.

## What a group is expected to correspond to

With one withheld family, `Unknown` alerts mix (a) the withheld family, which has several subtypes (Recon: HostDiscovery, PortScan, OSScan, VulnerabilityScan, PingSweep), and (b) false alarms: unusual benign traffic and atypical known attacks. Good groups separate (a) from (b) and, ideally, the subtypes of (a). Group IDs such as `pattern_001` are not attack names.

## Metrics

- **Grouping:**
  - coverage and noise fraction;
  - purity per group;
  - held-out capture: the share of withheld-family alerts that fall in groups where that family is the majority;
  - contamination of those groups;
  - family ARI/NMI, and subtype ARI/NMI computed over the withheld family's alerts.
  
  Family ARI is below 1 when a family splits into subtype groups. That is expected.
- **Simulated review:** for budgets 5/20/50, the analyst is simulated by revealing the labels of reviewed alerts only. Every review counts, false alarms included. Reported for each budget:
  - reviews until the first withheld-family alert;
  - subtypes seen;
  - groups confirmed as new;
  - share of withheld-family alerts explained;
  - false alarms wrongly confirmed.
  
  The same budget is compared against **random** review and **top-novelty** review.

## Comparing clustering methods

`scripts/compare_clustering.py` (module `iotids/clustering_compare.py`) runs after `cluster_alerts.py` on the same projected alerts. **HDBSCAN stays the predeclared primary method.** The alternatives are robustness checks, not a winner picked on withheld labels. Every number of groups is chosen without labels:

| Method | k |
|---|---|
| k-means, Ward (on a 5,000-alert subsample, then nearest centroid) | HDBSCAN's k (sequential check) |
| k-means | best silhouette, k = 2–25 |
| Gaussian mixture | lowest BIC, k = 2–25 |

HDBSCAN leaves noise; the others assign every alert. Three noise protocols keep the comparison fair:

- `same_points`: fit only on alerts HDBSCAN grouped; HDBSCAN noise stays noise.
- `full`: every alert assigned. The output also reports where HDBSCAN's noise ends up.
- `matched_noise`: the same noise fraction as HDBSCAN. The alerts farthest from their centroid (or least likely under the GMM) become noise.

Outputs, before labels are read:

- `agreement.json`
- `agreement_matrix.png`, the pairwise ARI on alerts grouped by both methods
- `method_assignments.npz`

Outputs, after labels are read:

- `comparison.json`
- `COMPARISON.md`
- `method_metrics.png`

```bash
python scripts/compare_clustering.py --export discovery/Recon_s17_b010/export \
    --groups discovery/Recon_s17_b010/groups --output discovery/Recon_s17_b010/comparison
```

## Run it

The holdout cache is temporary in the Kaggle sessions, so rebuild it once. `cache_holdout.py` is deterministic, but a rebuild in another session can change the normalization statistics by floating-point roundoff, and with them the exact fingerprint. The export then requires `--reference-cache`, pointing to the original `metadata.json`/`transform.json` saved with the core run, and accepts the rebuilt cache only if `scripts/cache_compatibility.py` finds identical populations and at most 1e-14 normalization drift. The audit is recorded in `manifest.json`, and the recomputed scores must still match the saved core predictions.

```bash
python scripts/cache_holdout.py --prepared PREPARED --output CACHE/Recon --holdout Recon
python scripts/export_discovery.py --run RUNS/Recon_grouped_mask_s17_m30/b010 \
    --cache CACHE/Recon --prepared PREPARED --output discovery/Recon_s17_b010/export
python scripts/cluster_alerts.py --export discovery/Recon_s17_b010/export \
    --output discovery/Recon_s17_b010/groups
```

Inputs on Kaggle (view access granted by the owner): `redaabid/iot-prepare-cli/1` for `PREPARED`, and `redaabid/iot-main-recon-s17/1` for the run directory. The primary checkpoint is fixed in advance by the brief: group mask, seed 17, 10% labels. The same commands apply to Web and Mirai once their completion batch is verified. Export needs one GPU or a few CPU minutes; grouping is CPU-only. Use a new output folder for every change: the export refuses a non-empty directory.

On Kaggle, the self-contained notebook `notebooks/05_alert_discovery.ipynb` runs these steps plus the method comparison on CPU. Generate it with `python tools/build_discovery_notebook.py` (add `--job-dir artifacts/kaggle_jobs --username USER` for a private job folder). It embeds the working-tree source and records the base commit and any uncommitted paths in `SOURCE_STATE.json`; regenerate it after committing.

Report figures for one finished run (funnel, review curve, group composition, subtype mixing, novelty scores, method trade-off): `python tools/plot_discovery_figures.py --run-dir discovery/Recon_s17_b010`.

Presentation figures in the team deck's style (Recon groups map, Recon/Mirai review curves, per-family curves, Recon group composition): `python tools/plot_presentation_figures.py --recon-run <Recon run dir> --mirai-run <Mirai run dir> --output <dir>`. Both need the full run directories from the Kaggle outputs (embeddings and evaluation truth), not only the saved evidence.

## Limits

- Only alerts above the frozen threshold are grouped. At this operating point the detector rejects about 16% of Recon (seed 17, 10% labels), so most withheld records never reach this stage.
- HDBSCAN settings are fixed, not tuned. Do not tune them on withheld labels and then report the same evaluation as untouched.
- Groups can mix families. The embedding never saw the withheld family, so failure to separate it is a legitimate finding.
