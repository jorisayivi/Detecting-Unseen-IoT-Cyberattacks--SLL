# Unseen IoT attack detection: literature review and 48-hour execution plan

**Team:** Abid Ahmed Reda, Joris Ayivi Togbassa, Julian Saiani
**Review date:** 16 December 2026
**Implementation update:** 17 December 2026; full proposal scope retained.

**Implemented protocol, 17 December:** the runnable source of truth is [the experiment plan](../OVERNIGHT.md), with a [20-page visual explanation](../visuals/project_walkthrough.pdf). The study adds a size-preserving shuffled-group diagnostic and mask-rate controls: 33 pretraining checkpoints, 96 neural fits and nine Isolation Forest fits. The random-feature control matches each example's hidden-feature count; it is not Bernoulli masking. At 30% masking, columnwise exposure may differ; the 50% ablation also matches marginal exposure in expectation. The actual groups are size statistics, protocol indicators, TCP flags/counts, traffic rate and IP header TTL. Maximum epochs are 30/60 with patience seven; the first GPU pilot and Recon chunk have completed; see [preliminary evidence](../evidence/README.md). Earlier configuration suggestions below are planning context, not the final settings. The first measured results are preliminary and do not establish superiority across seeds or held-out families.
**Submission:** 18 December 2026; exact submission time and permitted video duration remain to be confirmed.

**Literature/evaluation follow-up, 17 December:** [HM-STT](https://arxiv.org/abs/2612.25874), a 14 December preprint on different NF-v3 traffic datasets, reports strong held-out ranking with failed frozen-threshold decisions. This is relevant context for our own ranking/operating-point gap, not a directly comparable performance baseline. It further limits broad novelty claims for masked SSL plus unfamiliar-attack detection. See [metric priorities, conventional scores and the proposed next addition](../evidence/METRICS_AND_NEXT_METHOD.md). Our proposal's primary outcome is held-out recall at the benign false-positive target, not AUROC alone. No alternative method or threshold should be selected by optimizing the already observed withheld test labels.

**Status:** Research and proposed experiments. No training results have been produced or inferred in this review.

## 1. Recommendation

Keep the subject, but make the project a focused empirical study:

> **Does masking related traffic features together improve the detection of attack families absent from training, compared with independent feature masking and supervised learning, when labels are scarce?**

Follow the accepted one-page proposal: CICIoT2023 CSV, a type-aware masked MLP autoencoder, prototype-distance novelty detection, independent masking, a supervised MLP and Isolation Forest. Evaluate **1%, 10% and 100% labeled training data**, three complete family holdouts and three seeds. The 10% setting is the first implementation milestone; all three budgets belong to the main study. Keep the novelty detector fixed across neural representations.

This deep learning course project follows the accepted proposal. Its contribution is a domain-informed masking adaptation, controlled experiments and an explanation of the results. The literature establishes the underlying techniques; the report should cite them and describe our implemented work precisely. We aim to establish useful evidence for this setting rather than claim a new general-purpose learning algorithm.

Use the deadline to organize parallel work and result checkpoints, not to remove promised experiments in advance. Run independent seeds and holdouts across allocated GPUs and reuse eligible pretrained checkpoints across label budgets. Additional architectures, datasets, clustering and continual learning are outside the accepted core scope. Data integrity, reproducibility, ablations and clear interpretation remain essential even with abundant compute. No particular grade can be guaranteed without the instructor's detailed rubric.

## 2. Subject presentation in plain language

An IoT network contains cameras, sensors, gateways, and connected appliances. A monitor observes statistics such as packet sizes, rates, flags, and protocol indicators. A conventional classifier chooses among the labels used during training. When the test traffic behaves differently, it may confidently assign an unsuitable familiar label.

Our model should make three operational decisions: benign traffic, a recognized attack, or an unfamiliar pattern that warrants investigation. An unfamiliar pattern is not automatically a confirmed attack: a new legitimate application can also differ from training. We evaluate against labeled historical attacks to establish what the model can detect in this controlled setting.

For example, reserve the entire Recon family. Remove all its records before fitting preprocessing, learning embeddings, selecting parameters, or calibrating thresholds. Learn from benign traffic and the other families. At final testing, ask how often Recon traffic receives an unknown flag and how often ordinary traffic receives a false flag. Repeat with Web-based attacks and Mirai, subject to usable sample counts and split feasibility.

The unknown output does not provide the name of a new attack. The nearest familiar embedding prototype can give an analyst context, such as similarity to known scanning behavior. Its distance is not a calibrated probability or proof of common cause. Automatically naming a new class would require a separate discovery and analyst-labeling process.

Held-out historical families are a reproducible proxy for unfamiliar attacks. They do not demonstrate detection of real undisclosed exploits, deployment robustness, or resistance to an adaptive attacker. Known-class classifiers can sometimes generalize to held-out attacks; failure is a risk, not a mathematical certainty.

## 3. What the literature establishes

The search covered primary papers, proceedings, author repositories, producer dataset pages, and official compute-platform documentation. Queries combined open-set/unknown attack detection, masked/contrastive tabular learning, CICIoT2023, leakage, and dataset provenance. Coverage spans foundational work through 16 December 2026. This is a targeted, extensive first review, not an exhaustive systematic review with formal screening counts.

### Closest work and implications

| Work | What it studies | What we should take from it | Important difference or limitation |
|---|---|---|---|
| [Kitsune, NDSS 2018](https://arxiv.org/abs/1802.09089) | Online network anomaly detection with an ensemble of autoencoders. | A compact reconstruction model is a serious security baseline. | Its feature extractor and online setting differ from our CSV study. Reimplementing an ordinary AE would not reproduce Kitsune. |
| [Deep SVDD, ICML 2018](https://proceedings.mlr.press/v80/ruff18a.html) | Learns a compact normal-data representation for anomaly detection. | Separates representation learning from ordinary reconstruction. | Benign-only training is a different supervision regime. Avoid casually treating mixed known attacks as normal. |
| [OpenMax, CVPR 2016](https://arxiv.org/abs/1511.06233) | Adds unknown rejection using activation distances and extreme-value modeling. | Softmax confidence alone is not sufficient evidence of familiarity. | More calibration complexity than we need for the first implementation. |
| [Energy OOD, NeurIPS 2020](https://arxiv.org/abs/2010.03759) | Uses classifier logit energy as an OOD score. | Provides an inexpensive post-hoc scoring comparison. | Post-hoc energy and training with external outliers are different experiments. Use the former only. |
| [VIME, NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html) | Tabular representation learning through value reconstruction and mask estimation. | Feature corruption/reconstruction has an established tabular foundation. | Our simple masked AE is VIME-inspired, not a full reproduction of VIME. |
| [SubTab, NeurIPS 2021](https://arxiv.org/abs/2110.04361) | Learns tabular representations from feature subsets and multiple views. | Feature grouping and partial views already have substantial precedent. | Do not claim that grouping features is itself a new concept. |
| [SCARF, ICLR 2022](https://arxiv.org/abs/2106.15147) | Contrastive pretraining using random feature corruption. | The best first alternative SSL baseline if the core experiments finish. | Corruption may create implausible traffic. A contrastive model adds another objective and tuning burden. |
| [Anomal-E, 2022 preprint/2023 revision](https://arxiv.org/abs/2207.06819) | Self-supervised GNN representations using traffic edges and topology. | Communication structure can be useful when the data preserves it. | The original CICIoT2023 statistics do not give the host/edge identities required to construct the same graphs. |
| [RUIDS, Computers & Security 2023](https://jiansonglei.github.io/files/22RobustIDS.pdf) | Transformer-based masked context reconstruction for robust unsupervised intrusion detection. | A direct reason not to claim that masked reconstruction for IDS is novel. | Its temporal/context setting differs. Its experiment section uses the true test anomaly count to set rejection, unlike our known-only calibration. |
| [Farrukh et al., 2023](https://arxiv.org/abs/2309.07461) | Unknown IoT attack recognition with packet-image representations, stacking, and sub-clustering. | Unknown IoT attack recognition is an existing problem with multiple solutions. | Requires a different representation; its headline detection rate is not a target for our unmatched split. |
| [SAFE, 2025](https://arxiv.org/html/2502.07119v1) | Maps tabular traffic to images, trains a masked autoencoder, and applies a novelty detector. | The closest overall pretraining-plus-detector precedent. | Uses benign-only learning and four other benchmarks. We should cite it and describe our feature-vector approach as an adaptation. |
| [OpenTriIDS, Sensors, 9 October 2026](https://www.mdpi.com/1424-8220/26/20/6369) | Combines random-forest confidence, known-class prototypes, and unknown rejection on Edge-IIoTset/CICIoT2023. | Prototype rejection and familiar-class context are already explicit IDS techniques. | Public code is not deposited; the paper says it is available on request. Do not promise a full reproduction in 48 hours. |
| [MGPT-PCL-OSD, PLOS One, 24 November 2026](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0359792) | Multi-granularity SSL Transformer, prototype contrastive learning, open-set scoring, and analyst-confirmed updates. | Even the broader combination of SSL, prototypes, and unknown discovery exists. | Byte/packet/session/graph inputs and the update loop are far beyond our fixed-feature scope. Reproduction has not been verified. |

### Architecture evidence

[Gorishniy et al., NeurIPS 2021](https://arxiv.org/abs/2106.11959) established strong MLP/ResNet baselines and FT-Transformer for tabular learning. [Grinsztajn et al., NeurIPS 2022](https://arxiv.org/abs/2207.08815) show why tree methods remain essential on many tabular benchmarks. More recently, [TabM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html) uses parameter-efficient MLP ensembling and reports a strong performance/efficiency tradeoff. These results concern their benchmarks; they do not establish which model wins on our unseen-family task.

Implementation choice: retain the compact MLP and Isolation Forest comparisons in the accepted proposal. XGBoost/TabM are useful literature context and possible extra baselines after the main study, not replacements for promised work. A CNN assumes useful local structure; arbitrary CSV column order does not provide that. An LSTM needs genuine sequences rather than shuffled rows. An FT-Transformer can use feature tokens and feature identities without claiming temporal order, but adds implementation and compute cost.

### Reading published results correctly

| Example result reported by authors | Actual evaluation context | Interpretation for us |
|---|---|---|
| SAFE: average F1 of 96.79% across four datasets. | Binary novelty/anomaly evaluation on X-IIoTID, WUSTL-IIoT, Edge-IIoTset, MQTTset; benign training. | Useful evidence that the pipeline is plausible; not a comparable CICIoT2023 family-holdout score. |
| OpenTriIDS: operational macro-F1 of 76.81% on CICIoT2023 at its representative S1 point. | Its particular class split, confidence gate, and distance boundary. | A closer task, but different calibration and population prevent direct ranking. |
| MGPT-PCL-OSD: open-set AUROC of 93.7 ± 0.6% over its 15-run primary analysis. | Five CICIDS2017 holdouts, three seeds, richer inputs. | This is not a CICIoT2023 score or a required target for our project. |

There is no defensible universal winner from these numbers. A fair ranking requires identical records, family exclusions, preprocessing, label budgets, and calibration. We should reproduce compatible baselines on our own fixed manifests rather than place copied paper scores beside our results as if directly comparable.

## 4. Dataset decision

### Primary choice: CICIoT2023 CSV, with an explicit audit

The [producer](https://www.unb.ca/cic/datasets/iotdataset-2023.html) documents 105 devices, 33 attack types, and seven attack families, with extracted features and PCAP data. The [original paper](https://www.mdpi.com/1424-8220/23/13/5941) describes approximately 548 GB of raw captures. The original CSV observations are packet-window statistics, not necessarily independently identified bidirectional flows. The number of input columns and exact row total depend on the released copy and preprocessing; record our measured counts instead of assuming every mirror is identical.

Use the per-capture/per-attack files rather than an anonymous merged training table. The [bencorn Hugging Face mirror](https://huggingface.co/datasets/bencorn/CIC-IoT-2023/tree/main/CSV/CSV) exposes the attack directories and a README. Its tree API was read on 16 December 2026. This verifies a concrete acquisition route, not the contents or provenance of all files. The producer's registration form has not been submitted and original-download access is not confirmed. No large archive has been downloaded for this review.

The implementation preparation subsequently pinned mirror revision `dac6afc7c1f6242202abf6059932e4c4d166e662`: 309 CSV files totaling 8,919,841,668 bytes. Two bounded first-block previews, benign and Recon-PortScan, were actually read and contain **39 numeric feature columns with no label column**. Labels must be derived from their attack directories. This is not proof that every file has the same schema; the full-corpus audit remains necessary. It also differs from widely used 46-feature merged copies. The values include fractional aggregate protocol indicators, so they must not be silently cast to hard binary values.

Keep this immutable dataset version and hashes. Start with about 0.5–2 million eligible training records, retaining rare categories and enough benign examples, and scale toward several million after a functioning run. The initial size is for measurement, not a preemptive reduction of the full experimental matrix. At least tens of thousands of benign calibration/test examples are desirable for interpreting a 1% rejection target, but independent capture diversity matters more than raw row count. Never oversample the test set to create an apparently large sample.

### Alternatives and why they are not all part of the core

| Dataset | Useful characteristics and access evidence | Decision for this deadline |
|---|---|---|
| [CICIoT2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | Large IoT attack taxonomy and extracted CSV; public mirror directory verified. | **Core** for continuity and quick implementation; document split and label limits. |
| [CICIoMT2024](https://www.unb.ca/cic/datasets/iomt-dataset-2024.html) | Healthcare devices and multiple protocols; producer describes separate train/test PCAP and WiFi/MQTT CSV folders. | Potential second benchmark, not a required 48-hour deliverable. A published split still needs a leakage audit. |
| [IoT-23](https://www.stratosphereips.org/datasets-iot23) | 20 malware captures, 3 benign captures; labeled flow-only download advertised as 8.8 GB. Very large, with strong class/device imbalance. | Valuable independent setting later. Capture/device differences can confound attack novelty. |
| [TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) | Network CSV/Zeek/PCAP plus telemetry and OS logs; ground-truth event timestamps. Producer supplies a SharePoint download link. | Good industrial/defense context, but choosing the right subset and harmonizing features costs time. |
| [DataSense/CIC IIoT 2025](https://www.unb.ca/cic/datasets/iiot-dataset-2025.html) | Producer describes synchronized sensor/network data, 40 devices and 50 attacks across seven categories. | Interesting future multimodal industrial-security study; avoid a fresh alignment pipeline now. |
| [TabularIoTAttack-2024](https://www.unb.ca/cic/datasets/tabular-iot-attack-2024.html) | Re-extracts/augments traffic from nine datasets into CICFlowMeter features; producer says over one million records. | Possible later common-feature comparison. It overlaps CICIoT2023, so cannot automatically serve as independent external validation. |
| [CIC-YNU-IoTMal 2026](https://www.unb.ca/cic/datasets/ynu-iot-2026.html) | Multilayer traces from 10,000 malware samples across architectures; producer describes LLM-generated benign samples. | Different malware-analysis task and potential benign-source shortcut. Do not switch for novelty alone. |

### A recent candidate requiring caution

[IoT-PRISM, arXiv preprint dated 7 December 2026](https://arxiv.org/html/2612.10484v1), reports rebuilding CIC datasets, correcting reference labels, and introducing blocked time splits. It identifies recording artifacts in original columns including `IAT`, `Number`, and `Weight`. These are author findings from a very recent preprint, not independently reproduced facts about every mirror. They justify conservative feature exclusion and a sensitivity analysis, not a claim that dropping three columns repairs all labels or dependence.

The [Zenodo release](https://zenodo.org/records/24382005) API, README, schema and checksum list were successfully retrieved in this review. Metadata lists 27,780,501 rebuilt CICIoT2023 records in a 5.41 GB archive and a 250 MB CICIoMT2024 archive. The schema marks feature, identifier, label and sampling roles. Extraction/benchmark code is currently on request rather than publicly deposited. Full records, checksums and row-level equivalence were not verified.

This is a promising future alternative, but the accepted implementation uses the original CICIoT2023 CSV. Do not switch releases or mix their features/scores as part of the main experiment. For any future rebuild study, exclude labels/identifiers/analysis columns, respect train/test/gap and incomplete-history rules, and assess feature tags such as lookahead before making causal or online claims. Its predefined split does not automatically implement our attack-family exclusion.

## 5. Course connection, with exact PDF pages

All seven supplied PDFs were text-extracted locally: 447 PDF pages in total. The following mapping uses **1-based PDF page numbers**, not necessarily the printed slide numbers. The Generative file has numbering offsets. Lecture content was used as subject material, not as instructions overriding the user's deliverables.

| Lecture | Relevant PDF pages | Application |
|---|---|---|
| DL01-Introduction | 36; 61–63; 64–68 | MLP baseline; transfer/pretraining and fine-tuning; distinction between training, model selection and final assessment. |
| DL02-Backprop | 27–29; 34–45; 49; 54–60 | Softmax and losses; minibatch backprop/Adam; train-only normalization; regularization and early stopping. |
| DL03-CNNs | 25–26; 62 | Local spatial structure explains when convolutions make sense. Residual connections can inspire a tabular residual MLP if needed. |
| DL04-Seq2Seq | 12–16; 30–33 | Sequential dependence and LSTMs. Relevant only if valid ordered traffic sequences are available. |
| DL05-Transformers | 13; 21–28 | Self-attention, heads, feature interactions, normalization and skip connections; an FT-Transformer is a possible extension. |
| DL06-Generative | 24–29 | Latent representations, AE and VAE; PDF page 25 is printed slide 29, and page 27 is printed slide 31. The core uses a deterministic AE. |
| DL06-Frontier | 17–18; 24–27; 29–33 | SSL definition and downstream use; MAE; SimCLR and contrastive objectives. This is the closest link to our method. |

We adapt the principle of [MAE, CVPR 2022](https://arxiv.org/abs/2111.06377) from image patches to traffic features. This does not make the implementation a reproduction of the vision MAE: there is no need to copy its ViT architecture or 75% patch mask rate.

## 6. Implementation blueprint

### Data and model contract

Maintain a manifest with `record_id`, source path, provenance group if valid, split, original attack type, mapped family, and a feature-vector hash. Identifiers remain metadata and never enter the neural input. The loader supplies numeric features, missingness indicators, labels when permitted, and separately held metadata. Predictions should save true labels for offline scoring, predicted known labels, novelty scores, rejection decisions, model seed and run ID.

Use **known broad attack families plus benign** for the main classifier and prototypes, following the proposal's familiar-family output. Keep fine-grained attack labels as metadata for per-type error analysis. Exclude an entire family before learning anything. One center can poorly represent a heterogeneous family, so compare a single prototype with a small number of training-derived prototypes per known family as a detector ablation, reusing the trained encoder. Report known-family macro-F1 as well as operational benign/known-attack/unknown triage performance.

### Fixed initial configuration

These are starting choices for the pilot, not literature-derived optima or measured runtime guarantees:

| Component | Initial choice |
|---|---|
| Encoder | Input plus mask/missingness indicators → 256 → 128 → 64 latent dimensions; ReLU, LayerNorm, dropout 0.1. |
| Decoder | 64 → 128 → output reconstruction heads, used during pretraining only. |
| Known classifier | Linear head from the latent vector to eligible known families plus benign. |
| Optimization | AdamW, initial learning rate 1e-3, weight decay 1e-4; batch size 4096 if memory permits, otherwise 1024. |
| Pilot budget | 100,000 eligible training records; up to 5 pretraining epochs and 5 fine-tuning epochs. |
| Main budget | Approximately 0.5–2 million eligible records; initially up to 20 pretraining and 15 fine-tuning epochs, early stopping from known validation only. |
| Masking | Start near 30% hidden features on average, never all features; independent and grouped versions matched for actual average masked fraction. |
| Labels | Nested 1%, 10% and 100% class-stratified subsets of eligible training records; exactly the same labeled IDs for every neural method within a seed/holdout/budget. |

Do not assume that a column named protocol is a discrete category. The official CSV includes averaged protocol fields and averaged binary indicators. Audit unique values and ranges first. Use a categorical embedding/cross-entropy only for genuinely categorical columns; use numeric reconstruction for aggregate fractions. Do not round fractions into invented categories.

Replace non-finite numeric values with train-derived imputations and record missingness. Consider `log1p` for nonnegative heavy-tailed rate/count features; fit all scalers and clipping bounds on eligible training only. Keep binary/fraction fields interpretable. Drop constant and duplicate columns based on training data and disclose which columns remain. In the conservative original-CSV setting, exclude `IAT`, `Number`, and `Weight` from the main feature set pending audit. Their inclusion can be a labeled diagnostic, never the main headline.

### Representation learning and our extension

An ordinary masked record contains hidden feature values plus an explicit mask. The decoder predicts the original values, and the reconstruction loss is evaluated **only on hidden observed entries**. Average losses by feature/type so a large-scale count or a large group does not dominate. MSE/Huber suits standardized numeric statistics; categorical cross-entropy applies only if true categories are confirmed.

For independent masking, each eligible feature has the same hiding probability. For grouped masking, hide semantically related measurements together. For example, one rate column should not trivially disclose a masked near-duplicate rate column. Predefine disjoint groups covering timing, volume/size, rates, TCP flags/counts, and protocol indicators; validate the actual assignment against the loaded schema. Schema semantics and known training correlations may refine groups; test data cannot.

Groups have unequal sizes. Match the **feature-level** expected mask fraction by recording empirical coverage per column and per example; hiding one of five groups is not automatically comparable to hiding 20% of columns. Keep the same encoder, decoder, training pool, optimizer, update budget and downstream detector across the two masking variants. The extension hypothesis is that suppressing redundant shortcuts yields embeddings that transfer better to unfamiliar families. It can fail: masking a whole group may remove the only informative evidence or make reconstruction impossible.

After pretraining, discard the decoder and fine-tune the encoder plus classifier with eligible labels. Use class weighting or a balanced training sampler, with weights fitted on training only. Validation, calibration and test retain their documented sampling distribution. Fix all representation dimensions and use the same head for the supervised MLP trained from scratch.

### Novelty scores and decision rule

The primary score is distance to the nearest training-derived known-family prototype. Compute prototypes from labeled training embeddings after fine-tuning; standardize embedding dimensions with training statistics and apply a small variance floor. Use one prototype per family in the main comparison. A family may be multimodal; test three prototypes per family as a detector ablation, reducing the count when labeled support is insufficient and documenting that rule.

At inference, assign `unknown_suspicious` if the score exceeds a calibrated boundary. Otherwise return the known classifier's label. Save the nearest prototype and distance for context, but do not forcibly label a rejected sample with that class.

Two inexpensive post-hoc controls help separate representation quality from scoring: maximum-softmax rejection and logit energy with temperature fixed or selected on known validation only. Use consistent score direction: larger means more unfamiliar. Energy here means negative temperature times log-sum-exp of logits, not negative entropy and not the separate Energy-based Flow Classifier.

## 7. Evaluation protocol that answers the question

1. **Reserve unknown families first.** A main run holds out all Recon, all Web-based, or all Mirai records. No held-out record enters pretraining, normalization, correlation analysis, fine-tuning, prototype fitting, model selection or calibration. DoS/DDoS-only holdouts can be easy near-family transfer and should not be the sole novelty evidence.
2. **Preserve provenance.** First investigate whether capture/session groups can support independent known train/validation/calibration/test sets. File chunks from the same recording are not independent sessions. If capture independence cannot be established, use feature-hash-group-disjoint splits with disclosed residual temporal/session dependence. Never label this fallback chronological or deployment evaluation.
3. **Prevent duplicate leakage.** Hash the final unscaled input vector after the documented feature exclusions, before splitting. Exact duplicates across different original labels require investigation. Quarantine conflicting-label hashes or document a deterministic train-independent handling rule. Known and held-out records with identical retained features must not bridge training and test; quarantine such collisions and report the removed unknown support. Also inspect near-duplicate/correlation risk; exact hashing alone does not solve it.
4. **Separate validation and calibration.** A possible fallback group allocation is 60% known training, 10% known development, 10% known calibration and 20% known test. Choose at provenance-group level where possible; preserve group integrity even if ratios change. The unknown test pool contains only the reserved family, with all usable support counts reported. On a rebuilt release, retain official train/test/gaps and create development/calibration from eligible training without crossing documented temporal boundaries.
5. **Lock the label-budget protocol.** Include 1%, 10% and 100% eligible labels in the main study. Start with 10% to verify the pipeline, then complete the full matrix. The pretraining pool remains fixed and contains only eligible training records; it may contain unlabeled benign and known attacks. Define nested labeled subsets per seed and holdout, disclose rounding/minimum-support rules and realized counts. The budget applies to model-training labels; known validation/calibration labels are a fixed additional resource available equally to the methods. Their use must be disclosed rather than counted as zero-label evaluation.
6. **Calibrate on known traffic.** Set the novelty boundary at the benign calibration 99th percentile as the primary operating rule, with ties handled conservatively. This targets 1% benign unknown-flag rate on calibration; it does not guarantee 1% on test. Report the realized value and known-attack rejection. Do not optimize the threshold on withheld-family performance. No per-family threshold picked after viewing results.
7. **Use paired seeds and a frozen test set.** Seeds 17, 29 and 43 are a suggested fixed list. Pair model and labeled-sample seeds between methods. Select hyperparameters using known development and reconstruction metrics, then evaluate the predeclared experiments on test. An inspected test set cannot become an unacknowledged tuning set.

### Required metrics

| Metric | Definition and purpose |
|---|---|
| Unknown-family flag recall | Fraction of held-out-family test records assigned unknown at the known-only calibrated boundary; report each family. |
| Achieved benign rejection FPR | Benign test records assigned unknown / all benign test records. Report calibration and test rates separately. |
| Known-family macro-F1 | Before rejection and after rejection, counting rejected known records as errors in the latter. This detects a method that rejects everything. |
| Unknown-vs-known AUROC | Unknown positive; benign and known attacks negative. Include per-family results and a family-macro summary. |
| Unknown-vs-known AUPRC | Include the unknown prevalence, since precision depends on the mixture. |
| Total benign alert rate | Benign records predicted as either a known attack or unknown / benign records. This can exceed the novelty-rejection rate and must not be mislabeled 1% FPR. |
| Binary held-out malicious recall | Held-out records labeled either known attack or unknown. Distinguishes useful attack detection from correct unknown rejection. |
| Cost | Training duration, GPU model, peak GPU memory, parameter count and model-only batch throughput. Do not call this end-to-end live latency. |

Use mean and standard deviation over seeds, paired differences between methods, and per-family plots. Seeds measure training variability, not uncertainty over independent future networks. If valid capture blocks exist, a block bootstrap is preferable to treating millions of correlated rows as independent. Three seeds alone do not justify broad significance claims. AUPRC/operational triage scores should state the evaluation mixture and any capped sampling. Do not report class-balanced test accuracy as expected production performance.

## 8. Experiments, ordered by value

### Core runs

| ID | Representation training | Detector | Why required |
|---|---|---|---|
| B0 | Isolation Forest on the eligible unlabeled known training pool, with a fixed documented training cap | Outlier score, calibrated on benign known-calibration traffic | Non-neural anomaly/novelty baseline required by the proposal. Uses the same held-out-family exclusions. |
| B1 | Supervised MLP from scratch | Prototype distance; additionally softmax and energy post hoc | Measures the effect of pretraining using the same encoder and score. |
| B2 | Independent-feature masked AE, then fine-tuning | Same prototype score | Direct control for the masking extension. |
| B3 | Grouped-feature masked AE, then fine-tuning | Same prototype score | Proposed adaptation. |

Three neural settings × three holdouts × three label budgets × three seeds = **81 neural fine-tuning/training runs**. Pretraining is reusable within the same holdout/masking/seed, so two masking methods × three holdouts × three seeds require **18 pretrained checkpoints**, not a new pretraining for each budget. Isolation Forest adds **9 fitted runs**; its input pool is fixed and its results are label-budget-independent, so do not present repeated copies as independent evidence. Post-hoc scoring reuses the saved embeddings/logits. Never reuse a pretrained checkpoint across holdouts that expose each other's unknown classes.

The first pilot measures memory, throughput and convergence so the full study can be scheduled with realistic job sizes and parallelism. Scale toward several million training records as the proposal describes. Do not reduce the promised label budgets, baselines or seeds preemptively. If an actual resource or queue failure later prevents an experiment, document the affected run and discuss the consequence explicitly. Extend to the remaining families only after the principal matrix and proposed ablations are complete.

### First ablations, in priority order

1. B1 versus B2: effect of self-supervised pretraining.
2. B2 versus B3 with matched masking/update budget: effect of grouping.
3. Prototype versus softmax/energy on the same embeddings: effect of novelty scoring.
4. Compare the three label budgets across all primary holdouts: label efficiency, reusing eligible pretrained checkpoints.
5. Remove near-duplicate feature columns using training-only rules and repeat B2/B3 on one declared holdout. This tests whether grouping helps because of redundancy.
6. Compare mask rates such as 15%, 30% and 50% on one declared holdout at 10% labels, with matched masked fraction and update budgets between policies. Select the operational setting using known development data, not held-out attack results.
7. Compare single versus multiple prototypes on saved embeddings. These detector variants do not require new neural training.
8. Additional architectures or a second dataset are optional future work, not replacements for the accepted experiments.

### What counts as a successful project

Minimum scientific success means a working reproducible pipeline, an explicit training-time-unseen definition, strong baselines, a fair masking ablation, false-alarm-aware evaluation, and an explanation of where each method fails. This can support a good report even if grouped masking does not win.

A positive result would show a practically useful paired gain in held-out recall or AUROC for B3 over B2 and B1 at a comparable achieved false-alarm rate, without destroying known-class performance, and with consistency across more than one holdout/seed. A proposed ambition is roughly a five-percentage-point recall gain with no more than a two-point loss in known macro-F1; these are planning targets, not promised outcomes or an instructor grading rubric. Do not redefine success after viewing the test set. If methods have materially different achieved test false alarms, show curves and acknowledge the tradeoff.

A mixed or negative result is still useful if it establishes that a simple supervised/tree method remains competitive, grouping hurts particular traffic, or apparent gains disappear after auditing features. Do not fabricate an improvement to justify the proposal.

## 9. Implementation and collaboration context

The current implementation, verified data counts and source pins are in [project context](../PROJECT_CONTEXT.md). Use the [team handoff](../TEAM_HANDOFF.md) to choose an optional contribution, the [CLI guide](../KAGGLE_CLI.md) for execution and [next steps](../NEXT_STEPS.md) for the results-to-report sequence. Earlier ownership tables and initial infrastructure-discovery instructions have been replaced by those current documents.

## 10. Compute strategy

Use the verified Kaggle preparation once, then independent holdout/seed chunks. Two GPU workers run separate neural pipelines; CPU baseline jobs use their own sessions. Measure the first real chunk before allocating the remaining matrix. Preserve saved outputs, frozen source pins and actual device/package evidence. A configured runtime budget is not a measured ETA.

## 11. Five-page report and video plan

Use the [official CVPR LaTeX author kit](https://github.com/cvpr-org/author-kit). Its current main branch is updated for CVPR 2027; pin a version for the course and apply the **course's five-page limit excluding references**. Conference submission/anonymity/page-limit rules do not automatically replace course requirements. Keep the three authors unless the instructor requests anonymity. Do not alter margins or font sizes to force the report into five pages.

| Approximate space | Content |
|---|---|
| Page 1 | Abstract, practical problem, exact unseen-family definition, research question and modest contribution statement; concise related work. |
| Page 2 | Dataset/version, feature audit, class imbalance, label map and split/exclusion protocol; architecture figure. |
| Page 3 | Masking policies, reconstruction/fine-tuning, novelty score and calibration; implementation settings. |
| Page 4 | Main table by family, AUROC/known-F1/achieved-FPR, seeds and comparison to baselines. |
| Page 5 | Focused ablation/label-budget plot, error cases, limits, conclusion and compact reproducibility details. |
| After page 5 | References only, per the user's stated limit. |

Suggested primary result table: model, held-out family, unknown flag recall, achieved benign rejection FPR, unknown-vs-known AUROC, known macro-F1 after rejection, training time. Add a separate small row/table for total benign alert rate and binary malicious recall if space is tight. Never fill missing experiments with expected numbers.

For the eventual video, use an **assumed 6–8 minute** structure until the permitted duration is known: problem and unseen example; evidence from literature; data/split; architecture and group mask; main results; ablation/failure analysis; limitations and conclusion. All three members should explain their contribution. The companion `subject_briefing.tex` is a short subject briefing, not a presentation of results that do not yet exist.

## 12. Current next actions

Inspect the already submitted first neural and CPU baseline jobs. Verify their actual completion, populations, losses and metrics. Schedule remaining paired experiments using measured throughput, then produce tables/plots and the five-page report. The supporting references and reading matrix remain available in this directory. The submitted proposal stays unchanged; optional extensions are reported separately from its core benchmark.

## 13. Follow-up review, 18 December 2026: proposed final extension

**Decision status: approved on 18 December and implemented in the separate extension. The user explicitly removed GPU pilots; full-job submission follows local tests.** No benchmark improvement is established yet. See [the implemented protocol](../EXTENSION.md). The historical execution instructions above predate the completed 105-fit core; [FULL_RESULTS.md](../evidence/FULL_RESULTS.md) is the current core evidence. Preserve the submitted proposal and all original results.

The user currently plans around 19 December at 23:59 Europe/Paris, but the professor has not confirmed the cutoff. The live Kaggle quota checked during this review was 28.07 GPU hours remaining (1.93 used). These are platform-reported quota hours, not a measured training ETA. The existing CPU plotting job reports COMPLETE; its saved contents still require separate verification. Joris and Julian are still pursuing alert grouping and analyst-feedback adaptation.

### Observed problems and candidate explanations

- Group-mask unknown recall at 10% labels is 14.3%, 5.7% and 18.8% on Recon, Web and Mirai, respectively. It does not consistently exceed supervised training.
- The novelty-only benign rejection is about 1%, while the full classifier-or-novelty alert rule flags 20.6%, 21.4% and 25.7% of benign traffic. Calibration must account for both branches.
- Better global ranking is insufficient: Recon group-mask energy has mean AUROC 0.9653 but only 7.09% unknown recall at the benign-calibrated threshold, versus 14.31% recall for the primary prototype score.
- Reconstruction and cross-entropy do not explicitly optimize compact same-family embeddings for the subsequent distance detector. This is a plausible mechanism to investigate, not a diagnosed cause established by our results.
- Meaningful masking groups have not demonstrated superiority over shuffled groups. Do not present their semantic benefit as established when motivating an extension.

### Primary-source comparison

This is a targeted follow-up review, not an exhaustive systematic review. Papers describe different populations, modalities, supervision and thresholds; their headline scores are not directly comparable to ours.

| Work | Relevant finding | Implication and boundary |
|---|---|---|
| [FT-Transformer, NeurIPS 2021](https://arxiv.org/abs/2106.11959) | Feature-specific numerical/categorical tokenization, transformer blocks, and a CLS representation for tabular prediction. | A suitable attention backbone for our 37 measurements. It does not itself establish unknown-family detection improvements. |
| [Supervised Contrastive Learning, NeurIPS 2020](https://arxiv.org/abs/2004.11362) | Same-class positives and different-class negatives shape embedding geometry. | Motivates a metric objective during labeled fine-tuning. The original image method uses a projection head and a separate frozen-encoder classification stage; our proposed joint objective is an adaptation. |
| [SCARF, ICLR 2022](https://arxiv.org/abs/2106.15147) | Feature corruption produces contrastive views for tabular pretraining. | Supports tabular contrastive learning as a candidate. Its reported classification gains do not establish performance on our strict family-holdout task. |
| [SSCL-IDS, IFIP Networking 2024](https://www.kom.tu-darmstadt.de/assets/178ce317-528a-4013-944e-1cdf00f8c852/GRH24.pdf) | Contrastive learning from corrupted benign traffic for intrusion detection/generalization. | Direct precedent: do not claim that applying contrastive learning to traffic is new. Its benign-pretraining setting differs from our eligible known-family mixture. |
| [SSD, ICLR 2021](https://arxiv.org/abs/2103.12051) | Self-supervised representations plus Mahalanobis detection; supervised and few-shot extensions. | Representation learning and the scoring rule must work together. Contrastive open-set detection is established. |
| [Deep nearest neighbors, ICML 2022](https://arxiv.org/abs/2204.06507) | Nonparametric distances relax parametric feature-distribution assumptions. | A potential scoring control if time permits; avoid changing the score at the same time as every representation factor. |
| [VOS, ICLR 2022](https://arxiv.org/abs/2202.01197) | Samples virtual outliers from low-likelihood feature-space regions to train rejection. | A viable alternative with an explicit unknown-training signal, but synthetic outliers need not resemble real withheld attacks. |
| [NPOS, ICLR 2023](https://arxiv.org/abs/2303.02966) | Synthesizes outliers near low-density boundary embeddings without a global Gaussian model. | Addresses VOS's restrictive distributional assumptions, with extra sampling, memory-bank and distance-computation machinery. |
| [Understanding limitations of tabular SSL, 2024](https://link.springer.com/article/10.1007/s10044-023-01208-1) | On its ODDS benchmarks, SSL embeddings did not surpass raw-feature baselines; irrelevant embedding directions can hurt detection. | Counterevidence to automatic gains from more SSL or attention. Its smaller one-class benchmarks differ from ours. |
| [Understanding contrastive OOD limitations, 2022 preprint](https://arxiv.org/abs/2211.03183) | Benefits depend on instance/class discrimination and the inference rule; high-variance directions may help or hurt. | Compact supervised clusters are a hypothesis to test, not a guarantee of separating an excluded family. |
| [SiamXBERT, revised November 2026 preprint](https://arxiv.org/abs/2602.12183) | Pretrained language encoder plus Siamese meta-learning and a dual-modality traffic representation. | Language models are possible; their reported setup is more than directly feeding our CSV measurements to DistilBERT. Not the smallest extension of our current pipeline. |
| [ZeroSphere, December 2026 preprint](https://arxiv.org/abs/2612.03530) | Synthetic outliers, prototype/local distances and known-only calibrated score fusion on Wi-Fi AWID3. | A close recent unknown-detection precedent; no claim that geometric unknown training or score fusion is unprecedented. |
| [Operationally calibrated open-world IDS, online November 2026](https://link.springer.com/article/10.1007/s11416-026-00692-3) | Calibrated unknown detection plus conformal review; extra review raises both detection and benign workload. | Closely supports separating novelty-only performance from the complete alert burden. Its own stronger individual/ablated results also caution against blindly adding scores. |

### Recommendation: contrastive fine-tuning, with a controlled attention comparison

Retain masked reconstruction pretraining. During labeled fine-tuning, compare cross-entropy alone with cross-entropy plus a supervised contrastive term on normalized 64-dimensional encoder outputs:

`L = L_weighted_CE + lambda * L_SupCon`.

Two stochastic dropout views of each labeled record provide a guaranteed same-record positive; other records with the same available known-family label are also positives. This avoids asserting that arbitrary numerical feature corruption preserves an attack's identity. Only the selected fine-tuning labels may define class positives. A fixed starting temperature of 0.1 and lambda of 0.1 are proposed, not validated optimum settings. Applying the metric loss directly to the encoder and optimizing jointly with classification is an explicitly documented adaptation of SupCon.

Compare the original MLP with a small **FT-Transformer-style** encoder: 37 feature tokens plus CLS, feature identities, type-specific value embeddings, separate artificial-mask and missing-value handling, two transformer blocks, token width 64, four attention heads and FFN width 256. A 64-dimensional CLS output uses the same classifier and type-aware reconstruction interfaces. This is a proposed reduced configuration, not the paper's default architecture. It needs no text serialization, pretrained BERT, packet ordering, host graph or second dataset.

For an interpretable comparison, preserve the primary one-prototype distance definition and the known-only threshold procedure across representations. Additional scores are secondary controls. Neither attention maps nor feature-group perturbation scores should be advertised as causal explanations.

### Minimal useful comparison and controls

Primary extension setting: 10% labels; Recon/Web/Mirai; seeds 17/29/43. Use exactly the original eligible records, nested labels and family exclusions.

| Variant | Purpose | Existing or new |
|---|---|---|
| Supervised MLP, cross-entropy | Original supervised reference | Existing |
| Masked MLP, cross-entropy | Original masked reference | Existing |
| MLP from scratch, cross-entropy plus contrastive | Check whether masked initialization is necessary for any gain | New |
| Masked MLP, cross-entropy plus contrastive | Isolate the metric-objective change within the current backbone | New |
| Masked tabular transformer, cross-entropy | Attention-backbone control | New |
| Masked tabular transformer, cross-entropy plus contrastive | Combined candidate | New |

This requires **36 new fine-tuning fits and nine new transformer pretraining checkpoints** at the primary label budget. Transformer pretraining is shared between its two fine-tuning objectives. Existing MLP pretraining is reused; do not continue already fine-tuned checkpoints and then compare unequal fine-tuning exposure. Use matched optimization/update budgets for each within-backbone objective comparison. If a smaller batch or another training change is required, rerun the matching cross-entropy control rather than attributing that change to contrastive learning.

The user explicitly requested no GPU pilots after approving the design. Run local correctness tests and submit the complete primary comparison directly with frozen settings, original upper epoch limits and early stopping. Both transformer objectives use the same fixed optimizer/AMP recipe; the original MLP recipe is preserved. Disclose these architecture-specific optimization settings. No 1% extension or test-driven expansion is currently scheduled. The two saved full batches have 9.5-hour application caps each; these are resource limits rather than measured ETAs.

### Calibrate the complete alert rule as a separately measured addition

Keep the original novelty-only evaluation at its 1% benign calibration target. Also evaluate an end-to-end decision rule with a predeclared split of a 1% empirical benign alert budget: 0.5% for the novelty branch and 0.5% for an attack-confidence branch such as `1 - p(Benign)`.

An unfamiliar score above its threshold yields UNKNOWN. Otherwise, sufficiently high attack confidence yields the highest-scoring known attack family; otherwise the record is accepted as BENIGN. Measure the union of both alert events on calibration and test traffic. The empirical calibration union is bounded by the sum of the branch rates, but this is not a deployment guarantee and does not ensure better recall. Apply the same rule to old and new models. Report strict unknown recall, binary malicious recall, achieved total benign alerts and known-family macro-F1 separately; lowering false alarms by suppressing nearly all attacks is not success.

Success would be a repeatable improvement in unfamiliar recall at comparable achieved benign rejection, with acceptable known-family retention, and/or a better complete-system recall/false-alarm tradeoff. Higher AUROC alone is insufficient. Results may be mixed or negative. The previous held-out results have already informed this extension, so describe it as an analysis-motivated follow-up on the same benchmark, not an untouched external confirmation or a search for the best test seed.

### Course connection, originality and team interfaces

The supplied slides were reread through the saved PDF text extractions:

- `DL06-Frontier`, PDF pages 24-27: masked autoencoders; pages 28-33: contrastive family, SimCLR, augmentation and NT-Xent.
- `DL05-Transformers`, PDF pages 21-22 and 27-28: scaled/multi-head attention, transformer blocks, normalization and skip connections. Feature identities replace any claim of temporal CSV-column ordering.
- `DL06-Generative`, PDF pages 25-30: deterministic versus variational autoencoding and reconstruction/regularization. VOS's Gaussian feature modeling is an alternative idea, not an implemented VAE in our system.
- `DL02-Backprop`, PDF pages 49 and 54-60: train-only normalization, regularization, early stopping and dropout.

The contribution would be a traffic-specific implementation and controlled test of reconstruction pretraining, metric fine-tuning, attention and full-alert calibration. SupCon, transformers, synthetic outliers, prototypes and calibrated triage are established methods. This review does not establish that our combination is unprecedented, that it is the most original possible method, or that it will improve performance.

Preserve the 64-dimensional embedding/checkpoint/prototype export contract so the additional encoder can optionally feed Joris's clustering and Julian's analyst-feedback components. Their original fixed-checkpoint experiment remains independently valid and should not wait for this campaign. Updated-encoder feedback results must have their own identity; analyst labels never enter the zero-shot comparison.

For five report pages, aim for one shared pipeline figure, one compact architecture/objective ablation, and one team-level detection-to-feedback result. Do not allocate a page to each architecture or report all runs individually. The user's approval is recorded in the conversation; no results for the extension currently exist.
