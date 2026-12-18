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
| Report results and limits | All 105 core fits and the separate 36-fit extension verified; mixed gains and limitations reported |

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

On 18 December the user approved the [contrastive/Transformer extension](EXTENSION.md), explicitly skipping GPU pilots. Both saved jobs are now COMPLETE: 36 new fits, nine new pretraining checkpoints and 18 postprocessed original references at 10% labels, all verified across three seeds and three families. The full-alert rule is evaluated separately from the unchanged core. Read [extension results](evidence/EXTENSION_RESULTS.md): no consistent attention/contrastive recall gain, and a measured false-alarm versus unseen-attack recall tradeoff. Joris and Julian confirmed their separate grouping/feedback direction. The current planning assumption is 19 December 23:59 Europe/Paris; the professor's exact cutoff is still unconfirmed.

The complete declared core study is finished and verified: **105 evaluated fits and 33 SSL pretraining checkpoints**, using three seeds, three unseen families, all label budgets and the masking/score controls. All five saved version-1 training jobs are COMPLETE. Source/configuration identities, stage markers, exact selected populations and finite metrics were checked; no expected fit is missing. There are 37 passing local integrity/synthetic tests including the extension. Read [complete results](evidence/FULL_RESULTS.md) and [run status](RUN_STATUS.md).

The result is mixed: improved Recon/Web low-label ranking, no universal primary-recall gain, weak evidence that semantic group meaning helps, and excessive total benign alerts. The main report should lead with the proposal's unknown recall at the benign false-positive target. AUROC is supporting evidence. Conventional accuracy/precision/recall/F1 are in the [metric guide](evidence/METRICS_AND_NEXT_METHOD.md) and complete evidence files.

Mirai CPU and neural normalization values differ only by <=4.45e-16, while every selected-index hash and other metadata field is exact. Preserve both original fingerprints. An explicit aggregation-only audit accepts <=1e-14 drift in mean/median/scale with all other fields exact; it never relaxes a training or checkpoint-resume check. The evidence records that exception.

No core or approved extension training remains to submit. Final-alert calibration and the attention/contrastive comparison are complete, with verified results and figures in the extension evidence. The separate alert-discovery/analyst-feedback loop remains Joris and Julian's direction, reconfirmed by the user on 18 December; no results from their work are available here yet. Prepare the five-page report from completed evidence and add new results only after verification.

## Source pins and cleanup

All completed training jobs embed **`cb37cb5eb35d7e55b2773637eebeeb7be37d1387`**. They keep that source even as main evolves. The current cleanup removes obsolete platform launchers, updates documentation and uses a platform-neutral CPU-thread environment variable. Model equations, masks, split rules and evaluation definitions are unchanged.

The training identity hash includes source bytes, so a cleaned checkout can have a different hash even when the mathematical method is unchanged. Do not bypass a hash mismatch or resume an old output with changed code. For an interrupted existing chunk, retrieve that notebook with `kaggle kernels pull <owner/job> -m`, retain its embedded pin and settings, attach its saved output and set `RESUME_RUNS`. For new experiments, use a fresh namespace and record the new commit.

Notebook generation uses two commits: first commit source, build notebooks embedding that commit, then validate and commit notebooks. Each member's own job metadata must use their own account ID. Keep data/model input versions fixed and share private inputs separately from the GitHub code.

## Suggested parallel work and limits

[Team handoff](TEAM_HANDOFF.md) proposes alert discovery for Joris and few-shot analyst-feedback adaptation for Julian. Their usernames/GPUs identify possible execution owners; they are not permissions to operate someone else's account. The suggestions are optional. A teammate may choose a different relevant contribution after documenting how it connects to the core, its evaluation and its input/output interface.

For discovery/adaptation, combine all rejected discovery records, including false alarms; do not filter by true unknown labels. Keep reviewed discovery examples disjoint from future-query records. After labels are supplied, results are few-shot adaptation, not zero-shot unknown detection.

The final report is five CVPR-format pages excluding references, plus code and a results video. Current planning assumption: 19 December 2026 at 23:59 Europe/Paris; the professor has not confirmed the cutoff. Video duration also needs confirmation. The visual working guide is not the final report. Next: write from the complete verified core evidence, produce remaining score-distribution/curve diagnostics, and implement targeted operational/feedback additions separately. Do not start another architecture sweep to search for a favorable test score.
