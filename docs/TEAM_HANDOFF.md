# Team handoff and optional parallel work

Team: Abid Ahmed Reda, Joris Ayivi Togbassa and Julian Saiani. The username supplied for Joris is `jorisayivi`; Julian's Kaggle username is still needed for sharing private inputs. Both colleagues have their own GPU access.

## Understand the existing work first

Read [project context](PROJECT_CONTEXT.md), the unchanged [submitted proposal](proposal/proposal.pdf), and [run status](RUN_STATUS.md). The core implementation already includes data preparation, supervised MLP, random/group-masked SSL, Isolation Forest, prototype rejection, calibration, ablations and collection. The first neural and CPU baseline chunks are complete: 12 verified real fits. See the [first results](evidence/README.md), including limitations. The full 105-fit study is not complete.

Abid's current work is to finish the core runs, inspect their evidence and integrate results. The original proposal does not require a different encoder or a downstream discovery system. Keep the core benchmark independently complete.

## A complementary contribution to consider

One practical extension is: unfamiliar alerts, pattern grouping, analyst review, then few-shot recognition of the newly confirmed family. See the detailed [discovery and adaptation brief](DISCOVERY_AND_ADAPTATION_HANDOFF.md).

| Possible owner | Suggested component | Concrete output |
|---|---|---|
| Joris | Group rejected records using frozen encoder embeddings; select examples for review | Candidate pattern IDs, representative records, summaries and coverage/impurity metrics |
| Julian | Add analyst feedback and update prototypes from a few confirmed labels | Recognition on disjoint future-query records; label-budget and known-class-retention measurements |

**These are recommendations, not mandatory assignments.** The colleagues can accept them, adapt the division or choose another relevant idea. Agree on a bounded deliverable, shared input/output interface and clean evaluation before using long GPU jobs. Record the selected direction in a PR. No extra method is implemented merely because it appears in a brief.

The alternative [contrastive-learning brief](CONTRASTIVE_RESEARCH_HANDOFF.md) is background for another possible direction, not the current recommended task. Do not launch both extensions automatically. The five-page report must still explain the core work clearly.

## Work independently through your own CLI

1. Clone/fork with your own GitHub account; read AGENTS.md if using a coding assistant.
2. Create a focused branch, for example `research/discovery-adaptation`, or a branch named for the contribution you choose.
3. Follow [SETUP.md](SETUP.md) and authenticate your own Kaggle account.
4. Ask the input owner for view access to prepared data and the completed checkpoint output. GitHub code access does not grant Kaggle input access.
5. Test access and inspect existing jobs before submitting duplicates. Put new jobs under your own Kaggle username.
6. Develop against synthetic fixtures now; use the first frozen real checkpoint when available. GPU inference/fine-tuning runs remotely; grouping and prototype updates may only need CPUs.
7. Return source commit, notebook URLs, input/checkpoint identities, selected record IDs, metrics, plots and limitations in a focused PR.

No collaborator invitations, emails or submissions from another person's account have been performed. The members retain control of their accounts and contribution choices.

## Scientific interface

Core detection must never use the withheld family for fitting or model selection. Optional feedback work is a later stage: reviewed discovery examples and future-query records must be disjoint, and its scores must be labeled few-shot adaptation rather than zero-shot detection. Never assume a cluster is a true attack family without confirmation. Protect the original detector evaluation while adding a complementary capability.
