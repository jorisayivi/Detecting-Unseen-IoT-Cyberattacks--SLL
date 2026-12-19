# Complementary component: discover unfamiliar patterns and learn from analyst feedback

Optional recommendation for Joris and Julian: extend the detector with alert organization and learning from analyst feedback. They may accept, adapt or decline this idea and choose another relevant contribution. It is not a mandatory assignment or a requirement of the submitted proposal. Joris's Kaggle username is `jorisayivi`; Julian's is still needed for private input access. No invitations or emails have been sent automatically.

## The complete system

1. The core encoder learns from known traffic through masked reconstruction, then learns known-family classification.
2. The core prototype detector flags unfamiliar records.
3. Joris's component groups related flagged records into candidate patterns and selects representative examples for review.
4. Julian's component accepts a small number of analyst-confirmed labels, adds prototypes for a confirmed new family and evaluates recognition of later records.

Their work adds alert organization and adaptation. A group ID such as `pattern_001` is not automatically a new attack name. An analyst must confirm whether a pattern is an unfamiliar attack, a familiar attack or a false alarm before a class is added. Clustering is exploratory and may fail to align with attack labels.

This direction is related to [open world recognition](https://openaccess.thecvf.com/content_cvpr_2015/html/Bendale_Towards_Open_World_2015_CVPR_paper.html), which distinguishes rejecting unknown inputs from adding recognized categories later. We are adapting existing ideas to this traffic pipeline, not claiming the first discovery or incremental-learning algorithm.

## What is actually implemented and running

Isolation Forest, a supervised MLP, random-mask reconstruction pretraining, semantic-group reconstruction pretraining, fine-tuning, prototypes and threshold calibration are implemented. Synthetic checks passed. The first twelve real-data fits are verified; their results are preliminary.

The Kaggle CPU preparation `redaabid/iot-prepare-cli/1` has completed and all eight saved arrays passed shape/dtype/byte-length verification. The controller submitted `redaabid/iot-main-recon-s17`, and the CPU-only `redaabid/iot-baseline-recon` was separately submitted. Both are now COMPLETE with all twelve expected fits verified. The original browser preparation receipts are available but its saved feature matrix is missing, so that older version is not a valid training input. The first [source-linked results](evidence/README.md) are available; broader seed/family comparisons remain pending.

The first GPU chunk performs two SSL pretraining stages and nine downstream training fits: supervised MLP, random-mask SSL and group-mask SSL, each at 1%, 10% and 100% labels. Recon is excluded from every training/development stage. Isolation Forest is a separate CPU job; it is not secretly using GPU training. The entire predeclared core study contains 105 evaluated fits. Discovery/adaptation metrics are a separate component and must not be mixed into those counts or called zero-shot results.

## Ownership and work that can begin now

| Owner | Component | Immediate work | Real-data dependency |
|---|---|---|---|
| Abid | Detection and representation | Finish preparation, run core models, export frozen checkpoint and scoring artifacts | Complete saved dataset |
| Joris | Alert grouping and representative selection | Implement the label-blind export/cluster interface and test synthetic mixtures | One completed core checkpoint and prepared input |
| Julian | Analyst feedback and incremental recognition | Implement prototype updates and disjoint evaluation tests using synthetic fixtures | Same checkpoint and Joris's representative IDs |

Both colleagues have their own GPU access. Their jobs must be created under their own Kaggle usernames and authenticated accounts. GPU inference can export many embeddings; small clustering and prototype updates usually run on CPU. Optional final-layer fine-tuning can use their GPUs later, but is outside the minimum implementation. Available GPU credit is not a reason to retrain the same encoder unnecessarily.

Implementation can happen in parallel with core training. Real-data processing shares a checkpoint dependency: they do not have to wait to start writing code, but cannot claim real downstream results before that checkpoint exists.

## Fixed first experiment and clean evaluation

Use the seed-17 Recon group-mask encoder fine-tuned at 10% labels, with the existing one-prototype detector and frozen threshold. This checkpoint choice is specified in advance, not selected for the best Recon test score. Keep a supervised-encoder reference optional and separate from the primary implementation.

Keep all core data partitions and model-selection rules untouched. For this downstream component, deterministically divide the existing test record IDs into two equal buffers, discovery and future-query, using a fixed hash of the original record ID. Save the IDs and hashing rule before exposing labels. Both buffers include known and withheld-family traffic. This is a simulated arrival sequence, not a claim that the dataset has trustworthy timestamps.

The discovery stage sees only feature vectors, frozen embeddings, detector scores and record IDs. Apply the original threshold to both known and withheld-family discovery records, and combine all rejected examples before clustering. Do not choose inputs by the `test_unknown` file name or true attack label. Known-family rejections and benign false alarms must remain in the alert stream.

The original zero-shot experiment may still report its predeclared full-test metrics. The adaptation result uses only the disjoint future-query buffer and must be presented as few-shot post-feedback recognition. Once a family has supplied analyst labels, it is no longer unseen to the adapted system.

## Joris: discovery and triage

Implemented and run on the real corpus for Recon, Web and Mirai (seed-17 group-mask checkpoints, 10% labels). Method, results and limits: [ALERT_DISCOVERY.md](ALERT_DISCOVERY.md); saved outputs: [evidence/discovery/](evidence/discovery/).

Add an export entry point that loads the frozen checkpoint, its training configuration, saved `transform.json`, prototype normalization, prototypes and calibrated threshold. Stream prepared records in batches, reproduce the original embeddings/scores and emit a label-free discovery artifact. Keep benchmark truth in a separate evaluation-only file.

Suggested interface:

```text
discovery_alerts.npz
  record_id       original prepared-row IDs
  z               frozen encoder embeddings
  novelty_score   original calibrated detector score
  nearest_known   context from known-family prototypes

evaluation_truth.npz
  record_id, true_family, original_attack_type
```

Begin with a deterministic uniform sample of at most 20,000 rejected discovery records; save sampling IDs and the full alert count. Use only the existing known-training normalization for embedding distance. If dimensionality reduction is needed, fit it on known-training embeddings, not labels from the discovery/future-query population.

Use [scikit-learn HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html) as an initial density-based grouping method so that some examples may remain noise instead of forcing every alert into a group. Proposed fixed starting parameters are `min_cluster_size=50`, `min_samples=10`, Euclidean distance. Record the library/version. These are starting settings, not established optimum values. Do not tune them against withheld attack labels. Small synthetic mixtures can validate the code before any real-data execution.

Return cluster IDs, sizes, novelty-score summaries, exemplars nearest to each cluster center, distances to known-family prototypes and unclustered alerts. Select review representatives using only these observable quantities. Fixed budgets of 5, 20 and 50 reviewed records should count all queries, including known attacks and false alarms. Do not grant one free true label per cluster.

Useful operational outputs are a compact table of candidate patterns and their examples, plus a visual map for the video. Report clustering coverage, noise fraction, cluster impurity/unknown contamination and alerts represented per reviewed record. Reveal benchmark labels only after grouping to assess results. Report exclusions for ambiguous fine-grained attack labels; they must not be used to secretly filter the incoming alert stream.

## Julian: feedback and recognizing the newly confirmed family

Implement an explicit analyst-feedback function: selected discovery record IDs enter the interface, and labels are returned. For reproducible experiments, dataset labels simulate this oracle only for the queried discovery IDs. The system is not assumed to know the names or number of new attack families beforehand.

Start with a frozen encoder and prototype update. Keep the old embedding mean/scale and all old class prototypes fixed. Add a prototype for a newly confirmed family from its queried examples; do not create a new class for a cluster containing only known/benign records. Several clusters confirmed as the same family should map to the same analyst-provided label. Preserve unconfirmed groups as unfamiliar patterns.

Evaluate the same prototype-based prediction rule before and after adding the new prototype, with the same previously calibrated acceptance threshold. This keeps the before/after comparison interpretable; do not silently replace a trained softmax classifier with a nearest-prototype classifier only after adaptation. No future-query labels may fit prototype positions, thresholds, preprocessing or hyperparameters.

For budgets 0, 5, 20 and 50, report recognition recall for the newly confirmed family, overall macro-F1, old-known-family macro-F1 and its change, benign false-positive rate, and the number of reviewed examples that actually belonged to the unfamiliar family. If no novel family was confirmed within a budget, report that outcome rather than supplying hidden labels. A few labeled examples do not guarantee useful adaptation.

As an optional explanation output, replace one traffic-feature group at a time using eligible known-training donor examples and recompute novelty. Summarize score sensitivity across multiple donors for a few representative alerts. Call this model sensitivity, not a causal attack explanation. It must not alter the main detector's decisions or add uncounted labels.

## Shared inputs and CLI independence

The prepared notebook and the completed model notebook are private inputs. Abid can use each notebook's Share dialog to grant `jorisayivi` and Julian view access. The documented official CLI manages runs and outputs; it does not expose a collaborator-invitation command. Share both necessary inputs, because code access in GitHub does not grant access to private Kaggle files.

Each colleague authenticates locally with `kaggle auth login`. Before consuming GPU quota, test access with:

```powershell
kaggle kernels files redaabid/iot-prepare-cli/1 --page-size 200
kaggle kernels files redaabid/iot-main-recon-s17 --page-size 200
```

The second command will succeed only after the model run exists and access is granted. Their own discovery/adaptation job metadata must use IDs under their username and list the shared data/model notebooks in `kernel_sources`. They can then use `kaggle kernels push`, `status`, `logs` and `output` without editing cells in the browser. Do not use another person's credentials or modify the running core notebook in place.

Return a source commit, input/checkpoint hashes, selected record IDs, cluster/feedback artifacts, metrics and notebook URLs. This component is currently specified for implementation, not already trained or validated. It should run in a separate output namespace and have its own compact result table in the report.

## Minimal acceptance checks

Verify that original embeddings and novelty scores can be reproduced from the exported checkpoint; no oracle labels enter clustering or selection; discovery/future-query IDs never overlap; label budgets count all feedback; old prototypes stay fixed; and future-query labels are used only to calculate metrics. Test mixed false alarms, empty alert streams, all-noise clustering, conflicting analyst labels and a budget that confirms no new family. Preserve core checkpoint/cache identity checks.
