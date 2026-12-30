# AMIPO Common Evaluation Protocol (ACEP)
Version: 0.1 | Status: implementation baseline

## 1. Purpose

ACEP makes AMIPO privacy-protection experiments traceable and comparable without forcing different leakage tasks into one artificial benchmark. It governs evaluation design, evidence registration, comparison eligibility, and reporting. It does not replace the modality-specific attacker or protector implementations.

Research question:

> Can we systematically determine which protection mechanisms are effective against which identity-leakage threats, and what utility costs they impose?

## 2. Non-negotiable comparison rules

1. Compare only experiments with the same task semantics and evaluation unit.
2. Protected and unprotected conditions must use the same test examples, pair IDs, query IDs, candidate sets, labels, and split assignments.
3. Record the dataset version, source artifact, preprocessing, split strategy, seed, attacker architecture, training data, threshold-selection rule, and metrics.
4. Separate frozen attackers from adaptive attackers. Never report one as a substitute for the other.
5. Select models, thresholds, and operating points on validation data only. Test data is for final reporting.
6. Do not pool metrics across incompatible tasks or datasets. Report per-track results first.
7. A missing evaluation is `not_evaluated`, not zero leakage or zero utility loss.
8. Feature distortion is not downstream utility. Utility must be evaluated on a defined downstream task.
9. Record the number and meaning of seeds. Perturbation seeds on one fixed dataset/split are not independent dataset replications.
10. Preserve existing artifacts. Protocol validation is read-only and must not retrain models or rerun protectors.

## 3. Evaluation tracks

| Track | Task family | Primary comparison unit | Allowed primary metrics |
|---|---|---|---|
| A1 | Temporal Siamese-GRU pair verification | Identical pair rows / pair IDs | ROC-AUC, EER; F1 and threshold metrics secondary |
| A2 | Behavioural sequence pair classification | Identical pair rows / pair IDs | ROC-AUC, PR-AUC, F1, balanced accuracy |
| A3 | Stylometric bio pair classification | Identical LINKSOCIAL pair IDs | ROC-AUC, PR-AUC, F1, balanced accuracy |
| B | LINKSOCIAL IC pair classification / candidate ranking | Identical pair IDs; for ranking, identical query and candidate set | Classification metrics and ranking metrics reported separately |
| C | Metadata classification / FA-LDP | Identical identity/pair units, features, and split | ROC-AUC, PR-AUC, F1 and calibrated threshold metrics where available |
| D | Multimodal identity classification | Identical examples / identity rows and labels | ROC-AUC, PR-AUC, F1, balanced accuracy |
| E | Temporal retrieval (if present) | Identical query, gallery, and candidate construction | Recall@K, MRR, MAP, rank metrics |

A1, A2, and A3 remain separate subtracks even though all use pairwise classification. Track B classification and ranking outputs must not be mixed. MAP and MRR can be mathematically identical in a one-positive-per-query setup; if so, disclose this and do not count them as independent evidence.

## 4. Attacker protocol labels

- `original_baseline`: attacker trained and evaluated on unprotected data.
- `frozen`: attacker trained on unprotected training data and evaluated on protected test data, with original preprocessing and threshold frozen.
- `adaptive`: attacker retrained on protected training data; model/threshold selection uses protected validation data.
- `strong_adaptive`: an explicitly stronger attacker or attacker ensemble, with its additional knowledge and resources stated.

For each protocol, record training split, preprocessing fit scope, architecture, hyperparameters, seed, and threshold source. If a script implements only some protocols, register only those.

## 5. Split and leakage controls

The preferred split is identity-disjoint across train, validation, and test when the threat model requires generalisation to unseen identities. This must be verified from identity assignments, not inferred from pair row alignment.

For pair datasets:
- both endpoints must map to the declared pair split;
- pair IDs and labels must be identical between baseline and protected evaluation;
- no endpoint identity may cross splits when identity-disjoint evaluation is claimed;
- candidate ranking must preserve query groups and candidate membership.

If identity-disjointness is not established, record the actual split strategy as `unverified` or `not_identity_disjoint`; do not claim it.

## 6. Statistical reporting

Report mean, standard deviation, and per-seed values for multi-seed experiments. State exactly what varies across seeds. For paired conditions, report paired deltas on the same evaluation units. Confidence intervals and paired significance tests are recommended for final claims. Bootstrap resampling must respect dependence (e.g., identity/query clusters) where rows are not independent.

One-seed results are exploratory evidence and must be labelled as such. Five perturbation seeds on one fixed dataset do not establish cross-dataset robustness.

## 7. Utility

Each protection experiment must define:
- downstream task and dataset;
- utility metric(s);
- baseline and protected evaluation units;
- acceptable degradation threshold, if claimed;
- whether utility is measured under the same protection parameters as privacy.

If no downstream utility task exists, set `utility.status: not_evaluated`. Do not substitute feature-level distortion for task utility.

## 8. Evidence status

Use these statuses:
- `verified`: source, inputs, split, matching evaluation units, and outputs have been checked.
- `partially_verified`: some, but not all, required properties have been checked.
- `pending_artifact_check`: source-level design is understood; on-disk artifacts still need validation.
- `not_evaluated`: the evaluation does not exist.
- `incompatible`: comparison is invalid under ACEP.

## 9. Current known source-level findings

### AR(1) temporal
The protector perturbs timestamps with correlated noise and, when `preserve_sequence_order` is enabled, sorts perturbed timestamps before assigning them back to valid positions. The GRU feature rebuild recomputes hour and weekday cyclic features and `log_gap`, while retaining latitude, longitude, and log-distance. Therefore the GRU feature-protected artifact is not equivalent to the raw timestamp-protected artifact. Register the evaluator's exact feature artifact. Validate that the intended protected artifact was generated from the intended timestamp artifact.

### Stylometric LINKSOCIAL
The v2 evaluator uses the same identity pairs, labels, and splits for original, frozen, and adaptive conditions. Character and word TF-IDF vectorizers are fitted on training bios only. The original model and threshold are reused for frozen evaluation; the adaptive model/vectorizers are fitted on protected training bios and its threshold is selected on protected validation. It reports ROC-AUC and average precision from probabilities. The wrapper's default seed is 42; this is one-seed evidence unless additional runs are documented. The evaluator checks profile mapping and pair split consistency but does not itself prove identity-disjointness across splits.

## 10. Prohibited claims

Do not:
- call a protector successful solely because its feature values changed;
- call FA-LDP user-level differential privacy unless the accountant and adjacency definition establish it;
- pool results from different datasets, tasks, or candidate constructions into a single score without a justified common estimand;
- claim robustness from one seed;
- infer identity-disjointness from pair alignment;
- describe an untested attacker as defeated.
