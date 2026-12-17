# Project context for a new teammate or coding assistant

## Goal and submitted scope

Team: Abid Ahmed Reda, Joris Ayivi Togbassa and Julian Saiani. The course project concerns detecting IoT attack families that the model has never encountered during training. The submitted [one-page proposal](proposal/proposal.pdf) and its [LaTeX source](proposal/proposal.tex) are preserved unchanged.

The proposal commits to a compact masked-reconstruction encoder, limited-label classification, prototype novelty scoring, comparison with random masking/supervised MLP/Isolation Forest, and strict held-out attack families. We are implementing that scope; changing the compute host does not change the research problem. Group masking is a domain-specific extension of existing masked tabular learning, not a claim that SSL itself is new.

| Proposal item | Implementation / evidence |
|---|---|
| CICIoT2023, ample data | 309 pinned CSVs; 46,649,056 source records |
| Audit duplicates, labels and missing values | Full preparation, schema audit, feature hashes and conflicting-family quarantine |
| Keep duplicate groups within partitions | Canonical retained-vector hashes define indivisible partitions |
| Recover capture-independent splits if reliable | No trustworthy capture/session identifiers established; report hash-disjoint scope and provenance limits |
| Reconstruct hidden feature groups | `iotids/model.py`: typed masked MLP, decoder and semantic groups |
| Compare random masking | Same per-example hidden-count distribution, random individual-feature assignments |
| Fine-tune at 1/10/100% labels | Nested subsets shared between methods within seed and holdout |
| Prototype novelty score and known-only thresholds | `iotids/detection.py`, benign-only calibration target 1% |
| Hold out a complete family | Recon, Web and Mirai in separate experiments; excluded even from SSL |
| Baselines, ablations and three seeds | Implemented study plan: 105 evaluated fits, seeds 17/29/43 |
| Report results and limits | First 12 fits verified; broader comparisons pending |

The optional discovery/feedback component is additional work after detection. It is neither required by the submitted proposal nor implemented yet. Teammates can accept, adapt or decline it without invalidating the core study.

## Data already prepared

Verified saved input: **`redaabid/iot-prepare-cli/1`**. Do not use the earlier browser preparation version, which did not save its feature matrix. Do not repeat acquisition by default.

Dataset source: `bencorn/CIC-IoT-2023`, revision `dac6afc7c1f6242202abf6059932e4c4d166e662`, 309 CSV files and 8,919,841,668 source bytes. Each source file has a pinned integrity identity in `configs/ciciot2023_manifest.json`.

This release has 39 numeric fields, labels inferred from attack folders, and 37 retained input fields after dropping IAT and Number. Weight is absent. Groups are size statistics, protocol indicators, TCP flags/counts, traffic rate and IP header TTL. Fractional aggregate indicators are retained.

Full preparation found 15,185,778 unique feature-hash groups. Conflicting family labels quarantine 355,292 groups covering 17,366,336 raw rows. After duplicate collapse and quarantine, 14,830,486 unique family-consistent records remain. This changes the evaluation population and must be disclosed.

| Partition | Records |
|---|---:|
| Train | 8,898,719 |
| Development | 1,483,951 |
| Calibration | 1,482,270 |
| Test | 2,965,546 |

No model statistics are fitted globally. Each held-out-family cache fits transforms using its eligible known training pool, capped at two million records while retaining rare families. Test evaluation uses all eligible deduplicated rows unless a testing-only cap is explicitly declared.

Label percentages refer to the nested fine-tuning subset of that pool. Benchmark labels also construct family-balanced pools and development/calibration sets, so the percentages are not an estimate of the project's total annotation cost.

The complete saved feature matrix is `(14830486, 37)`, float64, 4,389,823,984 bytes including its header. Its metadata digest is recorded in [run status](RUN_STATUS.md). All eight arrays were checked by shape, dtype and full byte length through small range requests; the multi-gigabyte matrix was not downloaded to the laptop.

## Implemented models

- Encoder: MLP 256, 128, then 64-dimensional embedding, with LayerNorm and dropout 0.1.
- Reconstruction: losses only for hidden observed values, with continuous, bounded and categorical handling.
- Random masking: uniform individual-feature subsets conditional on the group policy's per-example hidden-count draws. The internal name `independent_mask` does not mean Bernoulli masking.
- Group masking: whole predefined traffic groups. At 30% expected masking, column marginals can differ from the random control. The 50% control and shuffled groups investigate that confound.
- Fine-tuning: known-family labels, nested budgets, class weighting, known-development checkpoint selection.
- Novelty: training-derived prototypes. One per class is primary; three per class, softmax and fixed-temperature energy are controls.
- Calibration: conservative 99th percentile of benign calibration scores; reject strictly above it. Actual test FPR and total alerts can differ.
- Isolation Forest: separate CPU novelty baseline, not a preprocessing stage for the neural encoder.

An unknown score does not identify a real exploit or prove maliciousness. Nearest-known-family output is context. True open-world class naming requires analyst confirmation.

## What has run and what has not

The implementation passed 21 local synthetic tests, including real child-process training of a nine-fit fixture and two exact-completion-schedule checks. Kaggle full-data preparation has completed and its saved arrays are verified.

The first GPU job (`redaabid/iot-main-recon-s17`) and the CPU baseline (`redaabid/iot-baseline-recon`) were submitted as version 1 and are COMPLETE. The GPU chunk has two SSL pretrains and nine downstream fits. The CPU chunk has three seeds. Their completion, success markers, metric files and source/cache identities are verified: nine neural fits and three CPU fits, 12 of 105. See [first evidence](evidence/README.md) and [interpretation](evidence/ANALYSIS.md).

On 17 December at about 16:13 UTC, all 93 missing fits were submitted as three saved version-1 jobs under `redaabid`: `iot-core-recon-completion` (33 fits), `iot-core-web-mirai` (54), and `iot-baselines-web-mirai` (6). All three reached RUNNING. They use the original frozen source `cb37cb5...`, not the newer default notebook bundle. Scheduling is inside the saved notebooks, so there is no local controller to keep alive. Do not duplicate these chunks; query live status and verify saved summaries after completion.

The dated [status snapshot](RUN_STATUS.md) and official CLI are the way to check current progress. A Kaggle status of COMPLETE is insufficient by itself: inspect `session_summary.json`, successful stages, missing fits and failures.

## Source pins and cleanup

The two submitted jobs embed **`cb37cb5eb35d7e55b2773637eebeeb7be37d1387`**. They keep that source even as main evolves. The current cleanup removes obsolete platform launchers, updates documentation and uses a platform-neutral CPU-thread environment variable. Model equations, masks, split rules and evaluation definitions are unchanged.

The training identity hash includes source bytes, so a cleaned checkout can have a different hash even when the mathematical method is unchanged. Do not bypass a hash mismatch or resume an old output with changed code. For an interrupted existing chunk, retrieve that notebook with `kaggle kernels pull <owner/job> -m`, retain its embedded pin and settings, attach its saved output and set `RESUME_RUNS`. For new experiments, use a fresh namespace and record the new commit.

Notebook generation uses two commits: first commit source, build notebooks embedding that commit, then validate and commit notebooks. Each member's own job metadata must use their own account ID. Keep data/model input versions fixed and share private inputs separately from the GitHub code.

## Suggested parallel work and limits

[Team handoff](TEAM_HANDOFF.md) proposes alert discovery for Joris and few-shot analyst-feedback adaptation for Julian. Their usernames/GPUs identify possible execution owners; they are not permissions to operate someone else's account. The suggestions are optional. A teammate may choose a different relevant contribution after documenting how it connects to the core, its evaluation and its input/output interface.

For discovery/adaptation, combine all rejected discovery records, including false alarms; do not filter by true unknown labels. Keep reviewed discovery examples disjoint from future-query records. After labels are supplied, results are few-shot adaptation, not zero-shot unknown detection.

The final report is five CVPR-format pages excluding references, plus code and a results video. Deadline: 18 December 2026; exact cutoff hour and video duration need confirmation. The visual working guide is not the final report. Next: verify completion batches, merge the five saved result jobs, examine seed/holdout consistency and ablations, then write only claims supported by completed runs. No extra model architecture is required before this core evidence is analyzed.
