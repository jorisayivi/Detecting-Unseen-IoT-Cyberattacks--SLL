# Understanding performance and choosing the next addition

Update: the full **105-fit** core is now complete. Read [complete results](FULL_RESULTS.md). The single-run metrics below remain a clearly scoped teaching example; later counts supersede earlier 18-fit progress notes.

The submitted [proposal](../proposal/proposal.tex) defines held-out attack recall at a 1% benign false-positive target as the primary metric. AUROC is supporting evidence. Earlier summaries led with AUROC and therefore gave an incomplete view of the main objective. Keep the proposal and the original experiment unchanged; make this priority explicit in the final report.

## What the remaining experiments can establish

The 93 fits are separate experiments, not 93 rounds that progressively improve one model. Repeated seeds measure variability; Web and Mirai test other unfamiliar families; mask-rate and shuffled-group controls test the proposed mechanism. Some configurations may perform better and others worse. They do not guarantee higher performance, and we must not select the best test result as though it were an unbiased final estimate.

The six remaining CPU baselines have completed and their summaries, success markers, source/configuration identities and per-holdout cache fingerprints are verified in [cpu_web_mirai.json](cpu_web_mirai.json). Together with the first twelve fits, **18 fits are verified**. The two neural completion jobs require separate live status/completion checks. All nine Isolation Forest seeds/families are now complete.

## Three different tasks

1. **Known-family classification:** for familiar traffic, choose Benign or a known attack family.
2. **Novelty detection:** decide whether a record belongs to a family excluded from training. A familiar attack flagged as unfamiliar is an error for this task, even though it is malicious.
3. **Malicious-traffic alerting:** decide whether to raise any attack/unknown alert. Both familiar and unfamiliar attacks count as malicious. This is the task that determines the full system's benign alert burden.

Accuracy, precision, recall and F1 must name their task and evaluation population. We cannot replace novelty recall with the easier binary malicious recall and claim that the system identified a new family.

## Definitions

For novelty detection, a true positive is a withheld-family record rejected as unfamiliar; a false positive is any known-family record incorrectly rejected as unfamiliar. A false negative is a withheld-family record accepted as familiar; a true negative is a known-family record accepted as familiar.

| Metric | Definition | What it answers |
|---|---|---|
| Accuracy | `(TP + TN) / all records` | How often is the binary decision correct? |
| Precision | `TP / (TP + FP)` | Among unfamiliar alerts, how many truly belong to the withheld family? |
| Recall | `TP / (TP + FN)` | What share of the withheld family is recognized as unfamiliar? |
| F1 | `2 * precision * recall / (precision + recall)` | How well are precision and recall balanced? |
| Benign novelty FPR | benign records rejected / benign records | How many benign records raise an unfamiliar alert? |
| Total benign alert FPR | benign records with any attack/unknown alert / benign records | How many benign records raise any system alert? |
| Macro-F1 | average of class-specific F1 scores | How well does the classifier serve rare and common classes? |
| ROC-AUC | ranking over the full threshold range | Do unknown records tend to score above known records? |
| Average precision | recall-weighted precision across thresholds | Does the ranking concentrate unfamiliar records near the top? |

Average precision is the saved precision-recall summary; it should not be silently relabeled as trapezoidal PR-AUC. Standard definitions and averaging conventions are documented in [scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html). A macro-F1 is the mean of per-class F1 values, not generally the F1 calculated from macro-precision and macro-recall.

## Actual conventional metrics already available

Fixed example: **Recon held out, seed 17, group masking, 10% labeled training pool, one-prototype novelty detector**. Values derive from the saved confusion matrix and exact decision counts, with no model or threshold change. See [supplementary metrics](first_recon_classic_metrics.json) and the [reproducible reporting tool](../../tools/report_standard_metrics.py).

| Task | Metric | Result |
|---|---|---:|
| Known-family classifier, before rejection | Accuracy | 76.90% |
| Known-family classifier, before rejection | Macro-precision | 63.99% |
| Known-family classifier, before rejection | Macro-recall | 76.29% |
| Known-family classifier, before rejection | Macro-F1 | 64.04% |
| Known-family classifier, after rejection | Macro-F1 | 63.72% |
| Unknown-family detection | Precision | 45.72% |
| Unknown-family detection | Recall | 15.91% |
| Unknown-family detection | F1 | 23.61% |
| Unknown-family detection | Accuracy | 95.35% |
| Unknown-family detection | Always-familiar baseline accuracy | 95.48% |
| Unknown-family detection | AUROC | 0.7212 |
| Unknown-family detection | Average precision | 0.1830 |
| Benign traffic | Novelty rejection | 1.01% |
| Benign traffic | Any attack/unknown alert | 18.85% |
| Withheld attack traffic | Any malicious alert, including a known-attack prediction | 76.34% |

There are 133,956 withheld-family records among 2,965,546 test records, only 4.52%. Predicting everything as familiar achieves 95.48% novelty accuracy and zero unfamiliar-attack recall. That is why a large accuracy alone is insufficient. Known-class accuracy of 76.90% answers a separate multiclass question.

The novelty confusion counts are TP 21,319; FP 25,309; FN 112,637; TN 2,806,281. The 25,309 false unfamiliar alerts include familiar attacks and benign records. They are not all benign false alarms.

At this same budget the supervised baseline has 18.99% unfamiliar recall, higher than the group model's 15.91%, but only 6.28% unfamiliar precision, compared with 45.72% for grouping. Its known macro-F1 after rejection is 57.54%, compared with 63.72%. The proposed model does **not** win the declared primary metric here; it has other favorable tradeoffs that need to be reported alongside that limitation. The one-seed, one-family result does not prove the main hypothesis.

The energy-score control's roughly 0.97 global AUROC similarly does not imply 97% accuracy or recall. Our ROC compares unfamiliar traffic with the mixture of all familiar families; the threshold constraint uses benign traffic. Those populations and operating points differ. Benign/known-attack/unknown score distributions and benign-only ranking diagnostics should explain the gap. The 1% calibration target is not a promise of 1% total alerts or a deployment guarantee.

## What counts as good performance

There is no universal accuracy or AUROC cutoff for this problem. A useful gain means higher unfamiliar recall at a comparable achieved benign false-alarm rate, reasonable precision, and limited damage to known-family classification, repeated across seeds and held-out families. Report mean and sample standard deviation, paired comparisons and per-family/per-type results. Three seeds characterize a small amount of training variability; they do not establish independent network generalization.

The current novelty recall/F1 and total benign alert rate are weak for an operational detector. The result is still useful project evidence: it identifies a concrete failure, distinguishes ranking from decisions, and gives a testable next improvement. Strong course work requires a coherent method, a clean evaluation, justified ablations, reproducibility and an honest explanation. No performance number guarantees a grade.

## Originality assessment

Masked tabular learning is established, including [VIME](https://proceedings.neurips.cc/paper_files/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html). [SAFE](https://arxiv.org/abs/2502.07119) already applies masked-autoencoder representations to intrusion anomaly detection. [SubTab](https://arxiv.org/abs/2110.04361) is another precedent involving tabular feature subsets. These precedents limit any broad claim that masking or grouping tabular features is new.

Our contribution is a domain-specific adaptation: mask related traffic features together, compare with matched-count random masks and shuffled groups, and evaluate limited-label learning under full family exclusion including SSL. The data audit and explicit practical-threshold analysis strengthen the empirical work. We have not established that this exact combination is unprecedented, and we should not call it a new state-of-the-art algorithm.

A fresh literature check also found [HM-STT](https://arxiv.org/abs/2612.25874), a preprint submitted 14 December 2026. It reports a held-out-family ranking/threshold gap on different NF-v3 datasets. Its scores are not directly comparable to ours. Its existence reinforces the relevance of threshold transfer while further limiting broad novelty claims about combining masked learning and unknown detection.

## Recommended next implementation

**First, improve the end-to-end operating rule.** Preserve the frozen core study. In a separately named experiment, calibrate the actual final alert decision on known calibration traffic, rather than treating benign novelty rejection as the entire system's false-alarm rate. Reuse the saved test logits, scores and checkpoints; obtain benign calibration class probabilities by a small inference pass if needed. This is mostly postprocessing/inference, not another large training campaign.

One transparent fixed starting policy allocates half of a 1% benign calibration alert budget to the novelty branch and half to a classifier attack-confidence branch. Combine them with an OR rule. At those empirical calibration thresholds, the union's false-alarm rate is at most the sum of the two branch rates; independence is not required. Test FPR must still be measured and may differ. Both recall and total alerts must be reported: suppressing nearly every alert would not constitute a useful improvement. Select the policy without withheld test labels and describe it as a secondary extension prompted by the core analysis.

**Second, implement alert discovery plus analyst-feedback adaptation.** This is the coherent optional extension already specified for Joris and Julian in the [handoff](../DISCOVERY_AND_ADAPTATION_HANDOFF.md). It follows the established [open-world recognition](https://www.cv-foundation.org/openaccess/content_cvpr_2015/html/Bendale_Towards_Open_World_2015_CVPR_paper.html) idea of rejecting unfamiliar inputs and learning confirmed categories later. It adds a system capability; it is not a newly invented learning paradigm.

- Group all unfamiliar discovery alerts, including familiar attacks and benign false alarms; select representative examples without reading their truth labels.
- Compare the selection policy with random review under the same 5/20/50-label budgets, counting every reviewed record.
- Use analyst-confirmed labels, simulated explicitly with dataset labels, to add a new-family prototype to a frozen encoder. A cluster ID alone cannot name an attack.
- Evaluate a disjoint future-query buffer, reporting new-family precision/recall/F1, known-family retention, total benign alerts and label cost. Use the same prototype classification rule before/after feedback so the comparison is fair.
- Report it as few-shot post-feedback recognition. It does not retroactively improve the original zero-shot score. This is a secondary experiment on the benchmark; do not describe a reused test population as a wholly untouched external test.

These two additions address usability and adaptation while preserving the submitted core. A large new architecture is lower priority than finishing the evidence, correcting the alert decision and showing that feedback adds measurable value.
