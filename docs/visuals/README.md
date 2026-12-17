# Visual guide

[project_walkthrough.pdf](project_walkthrough.pdf) explains the project in 20 pages with nine vector figures. It covers the data, unseen-family boundary, masks, encoder, reconstruction losses, fine-tuning, prototypes, thresholds, experiments and video story.

The guide was built during initial Ruche setup. See [current run status](../RUN_STATUS.md) for the subsequent job submission. No benchmark performance is shown. The embedding illustration is synthetic; mask-rate bars are calculated policy probabilities.

The guide's original local workspace used a `project/` subdirectory. In this repository, code directories such as `scripts/`, `iotids/` and `hpc/` live at the root, and setup commands are in [SETUP.md](../SETUP.md) and [OVERNIGHT.md](../OVERNIGHT.md).

The editable LaTeX source and vector figures are included. With Tectonic installed, run `tectonic project_walkthrough.tex` from this directory to rebuild it. The final five-page CVPR report will be written after experiments have produced verified results.
