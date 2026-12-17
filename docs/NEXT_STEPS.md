# After the first results

## 1. Establish that the results are valid

Retrieve session summaries, metrics, histories, hardware/packages and provenance. Confirm nine main fits and three CPU baseline seeds, or explicitly list missing stages. Check the pilot, worker exit codes, finite losses, selected checkpoint epochs and saved files. A remote COMPLETE status alone does not establish a complete application run.

Verify the intended holdout, seed, label budgets, known-only transforms, dataset pin, actual train/test counts and labeled subset identities. Keep synthetic fixtures, pilots and optional extensions out of benchmark aggregation.

## 2. Inspect what the first experiment says

Compare supervised, random-mask SSL, group-mask SSL and Isolation Forest using their applicable metrics. Report unknown AUROC/average precision, recall at the frozen threshold, observed benign rejection and total-alert FPR, and known-family macro-F1. Plot learning curves and label efficiency. Inspect failures; do not tune against the same withheld test results and call the retest untouched.

Use the measured runtime and memory to schedule remaining seeds/holdouts/ablations. Preserve the full intended protocol and report actual missing evidence if any. Three seeds support variability estimates; one favorable run is not a final conclusion.

## 3. Coordinate remaining work

Agree on owners and job IDs before launching additional chunks through each person's own account. Share verified preparation and completed model outputs privately. Joris and Julian may choose the recommended discovery/feedback component or another coherent contribution; see [TEAM_HANDOFF.md](TEAM_HANDOFF.md). Their optional work must not delay collecting the core results or contaminate its held-out evaluation.

## 4. Merge compatible outputs

Attach final outputs to the collection notebook or use `merge_kaggle_results.py`. The merger checks cache populations and conflicting duplicate fits. Inspect completion counts before calculating seed means; do not substitute zeros or estimates for missing models. Preserve all source/configuration identities, and use the final continuation of a partial job rather than conflicting duplicates.

## 5. Produce the report, video and code submission

Use the course's CVPR template requirement: five body pages excluding references. Keep the submitted proposal unchanged. Suggested allocation: problem/related work, dataset/protocol, method, main results, then ablations/errors/limits. Include a pipeline figure, a main metric table, label-efficiency/ablation plots and measured runtime. Distinguish calibration targets from achieved test FPR, hash-disjoint records from independent captures, and zero-shot detection from optional few-shot adaptation.

Build the results video around the same measured evidence: problem, exact unseen-family boundary, data, model, experiments, results, failures and limits. All three members should be able to explain the shared pipeline. Confirm the permitted video duration and exact 18 December cutoff hour from the course portal.

Before submission: rebuild the report, verify five-page body and references, check video playback, run relevant code checks, and verify the submitted archive contains reproducible code/configuration plus compact results and references. Keep credentials, raw data and local environments out of the submission.
