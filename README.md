# Detecting Unseen IoT Cyberattacks

Deep Learning project using CICIoT2023. The system has three stages:
1. Learn traffic representations through masked reconstruction, then classify familiar traffic and flag unfamiliar patterns.
2. Group unfamiliar alerts without labels and select examples for review.
3. Add analyst-confirmed families through new prototypes, keeping the encoder frozen.

## Code

| Folder | Contents |
|---|---|
| `iotids/` | Preprocessing, MLP and Transformer models, novelty scoring, grouping and prototype adaptation. |
| `scripts/` | Data acquisition, preparation, training, evaluation and result collection. |
| `configs/` | Pinned dataset, feature groups, experiment settings and original checkpoint configuration. |
| `tests/` | Synthetic checks for data separation, masks, training, metrics, grouping and feedback. |
| `tools/` | Result plots and standard metric summaries. |

## Reproduce

Use Python 3.12 and a suitable PyTorch CUDA installation for neural training.
From this directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/download_data.py --output data/raw
python scripts/prepare_data.py --data data/raw --output data/prepared
python scripts/build_caches.py --prepared data/prepared --output data/cache
```

The [CICIoT2023 dataset](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
is downloaded from the pinned `bencorn/CIC-IoT-2023` CSV mirror. Skip preparation
if verified prepared data and caches are available. Full preparation needs
substantial RAM and disk space; tests use synthetic data only.

Run one core neural pipeline and one Isolation Forest fit:

```bash
python scripts/train.py --kind gpu --index 0 --cache-root data/cache --output runs/core --device cuda
python scripts/train.py --kind cpu --index 0 --cache-root data/cache --output runs/core --device cpu
```

Repeat GPU indices 0 to 59 and CPU indices 0 to 8 from
`configs/overnight_plan.json` for the complete matrix. Each neural pipeline can
include several label budgets. Collect results with:

```bash
python scripts/collect_results.py --runs runs/core --output results/core
```

The attention/contrastive follow-up imports **original saved core checkpoints
and their exact caches**, supplied separately in `saved_core_inputs`:

```bash
python scripts/train_extension.py --cache data/cache/Recon --inputs saved_core_inputs --output runs/extension/Recon_s17 --config configs/extension_v1.json --holdout Recon --seed 17 --device cuda
```

Repeat for Recon, Web and Mirai with seeds 17, 29 and 43. Use
`scripts/extension_inputs.py` to restore original caches when needed. Its source
checks require historical core outputs; newly retrained checkpoints are not
accepted as replacements. Do not bypass identity checks or resume old runs
with changed code. Raw data, caches, weights and predictions are not included.

For discovery and feedback, start from the saved seed-17, 10%-label fit:

```bash
python scripts/export_discovery.py --run runs/core/Recon_grouped_mask_s17_m30/b010 --cache data/cache/Recon --prepared data/prepared --output runs/discovery/Recon/export --device cuda
python scripts/cluster_alerts.py --export runs/discovery/Recon/export --output runs/discovery/Recon/groups
python scripts/compare_clustering.py --export runs/discovery/Recon/export --groups runs/discovery/Recon/groups --output runs/discovery/Recon/comparison
python scripts/adapt_feedback.py --discovery-dir runs/discovery/Recon --output runs/adaptation/Recon
```

Repeat discovery for Web and Mirai; feedback was evaluated on Recon and Mirai.
The exporter creates disjoint discovery and future-query buffers. Only directly
reviewed labels are used to build new prototypes.

## Evaluation

The audited corpus has 14,830,486 unique, family-consistent records and 37
attributes. Recon, Web and Mirai are withheld separately from every detector
fitting stage, including preprocessing and unlabeled pretraining. Feature hashes
separate partitions; they do not establish independent captures or devices.

The 1%, 10% and 100% budgets are nested familiar-label subsets of a capped
two-million-record training pool. Unfamiliar recall measures Unknown outputs
at a 1% benign novelty calibration target; AUROC measures score ranking.
Complete-alert calibration is a separate comparison. Discovery coverage applies
to sampled alerts, while adaptation evaluates disjoint future records.

The implementation derives from merged commit `3a38efa`. Original training
pins are `cb37cb5` (core) and `1768ede` (follow-up); saved runs retain those identities.
