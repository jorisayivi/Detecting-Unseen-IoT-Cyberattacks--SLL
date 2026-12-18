# Analyst-feedback prototype adaptation

Optional downstream extension evaluating few-shot prototype addition on top of the frozen discovery bundles. This module does not modify the frozen encoder, normalization, known prototypes, benign-calibrated threshold, or core benchmark results.

## Scope and inputs

Evaluated on the seed-17 grouped-mask runs (30% masking, 10% labeled fine-tuning) exported by the discovery pipeline:

- **Recon holdout**: bundle `jorisayivi/iot-discovery-recon-grouped-mask-s17-m30-b010` (`tau = 0.8501`, `13,430` held-out records in `future_query`, `max_score_reproduction_diff = 0.0`).
- **Mirai holdout**: bundle `jorisayivi/iot-discovery-mirai-grouped-mask-s17-m30-b010` (`tau = 1.0551`, `34,389` held-out records in `future_query`, `max_score_reproduction_diff = 0.0`).
- **Web holdout**: excluded because `0.4%` upstream `Unknown` precision leaves negligible withheld signal within small analyst review budgets (`B <= 50`).

A deterministic record-ID hash split (`splitmix64`, salt `20261217`) separates the `20,000` discovery alerts above `tau` from the `1,482,661` future-buffer records, evaluated on the fixed `300,000`-record `future_query` sample with zero record-ID overlap.

## Protocol

For each budget `B` in `{0, 5, 20, 50}`, a simulated analyst reveals true family labels only for the first `B` queried records, counting every false alarm against `B`:

- **Grouped (`per_group`)**: follows the discovery review queue and adds one new prototype per confirmed unfamiliar group.
- **Grouped (`per_family`)**: uses the same review queue and averages all confirmed unfamiliar queries into one prototype per new family.
- **Random (`per_group`)**: samples alerts uniformly from the discovery buffer (`np.random.default_rng(2027)`).
- **Top novelty (`per_group`)**: queries alerts in descending order of novelty score.

Both `B = 0` and `B > 0` classify standardized embeddings with the exact mean-squared-distance nearest-prototype rule against `tau`. Confirmed false alarms never create a new class. Because analyst labels are used for `B > 0`, reported figures measure few-shot post-feedback adaptation rather than zero-shot detection.

## Verified results

Complete records and metrics are saved in [adaptation_recon.json](evidence/adaptation_recon.json), [adaptation_mirai.json](evidence/adaptation_mirai.json), and [adaptation.pdf](evidence/figures/adaptation.pdf).

### Recon withheld (13,430 held-out future records)

| Policy | Budget `B` | Held-out used | Recognized (%) | Still `Unknown` (%) | Old-class macro-F1 change (pp) | Benign alert rate (%) | Known taken |
|---|---:|---:|---:|---:|---:|---:|---:|
| No feedback | 0 | 0/0 | 0.00 | 15.69 | 0.00 | 20.75 | 0 |
| Grouped (per-group) | 5 | 1/5 | 3.40 | 12.41 | 0.00 | 20.75 | 37 |
| Grouped (per-group) | 20 | 10/20 | 16.88 | 1.68 | -0.74 | 20.75 | 82 |
| Grouped (per-group) | 50 | 33/50 | 18.00 | 1.18 | -1.38 | 20.75 | 395 |
| Grouped (per-family) | 20 | 10/20 | 14.65 | 3.42 | -0.21 | 20.75 | 19 |
| Grouped (per-family) | 50 | 33/50 | 15.22 | 2.96 | -0.21 | 20.75 | 21 |
| Random (per-group) | 20 | 9/20 | 20.07 | 0.71 | -1.32 | 22.07 | 899 |
| Random (per-group) | 50 | 24/50 | 20.69 | 0.59 | -1.39 | 22.07 | 948 |
| Top novelty (per-group) | 50 | 0/50 | 0.00 | 15.69 | 0.00 | 20.75 | 0 |

### Mirai withheld (34,389 held-out future records)

| Policy | Budget `B` | Held-out used | Recognized (%) | Still `Unknown` (%) | Old-class macro-F1 change (pp) | Benign alert rate (%) | Known taken |
|---|---:|---:|---:|---:|---:|---:|---:|
| No feedback | 0 | 0/0 | 0.00 | 27.86 | 0.00 | 27.50 | 0 |
| Grouped (per-group) | 5 | 5/5 | 30.47 | 0.20 | -0.53 | 27.50 | 5,234 |
| Grouped (per-group) | 20 | 18/20 | 30.59 | 0.20 | -0.55 | 27.50 | 5,428 |
| Grouped (per-group) | 50 | 42/50 | 30.64 | 0.20 | -0.60 | 27.50 | 5,883 |
| Grouped (per-family) | 50 | 42/50 | 30.40 | 0.20 | -0.48 | 27.50 | 4,791 |
| Random (per-group) | 50 | 45/50 | 31.08 | 0.11 | -1.67 | 27.50 | 6,930 |
| Top novelty (per-group) | 50 | 3/50 | 0.11 | 27.79 | -0.01 | 27.52 | 309 |

### Subtype recovery at `B = 50` (grouped review, per-group prototypes)

- **Recon**: Host discovery (`n = 2,574`): `49.15%` recognized / `0.23%` unknown / `50.62%` called known; Port scanning (`n = 1,503`): `30.41%` / `0.60%` / `69.00%`; OS fingerprinting (`n = 1,780`): `20.67%` / `1.01%` / `78.31%`; Vulnerability scanning (`n = 7,499`): `3.96%` / `1.65%` / `94.39%`; Ping sweep (`n = 44`): `0.00%` / `4.55%` / `95.45%`.
- **Mirai**: UDP flood (plain) (`n = 10,907`): `96.54%` recognized / `0.09%` unknown / `3.36%` called known; GRE Ethernet flood (`n = 12,765`): `0.03%` / `0.05%` / `99.92%`; GRE IP flood (`n = 10,717`): `0.02%` / `0.49%` / `99.50%`.

## Reproducing checks and figures

Run the adaptation evaluation from a downloaded discovery bundle, regenerate the figure and LaTeX table from saved evidence, and run the synthetic test suite:

```bash
python scripts/adapt_feedback.py --bundle <discovery_bundle_dir> --output runs/discovery_adaptation_recon
python tools/plot_adaptation_figures.py --recon docs/evidence/adaptation_recon.json --mirai docs/evidence/adaptation_mirai.json --output runs/report_adaptation
python -m unittest discover -s tests -v
```

## Limits

- Adaptation can only recover held-out records that cross `tau` as `Unknown` upstream. Subtypes mapped directly to familiar classes (`94.39%` of Vulnerability scanning and over `99.49%` of both GRE Mirai floods) are not recovered by downstream prototype addition.
- Results cover a single training seed (`17`) and one hash-disjoint test sample per held-out family.
