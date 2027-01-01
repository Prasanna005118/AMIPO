# Baseline 5 — Shen RULE-Inspired Cross-Platform Feature Hiding

## Source and adaptation status
**Source:** “Defending against User Identity Linkage Attack across Multiple Online Social Networks,” WWW 2014 Companion, DOI `10.1145/2567948.2577208`.  
**AMIPO classification:** matched adaptation, not direct reproduction.

The source RULE method hides per-profile attributes under its own linkage threat model. AMIPO adapts the idea into global masking of pairwise comparison features in LINKSOCIAL. This distinction is central: the result is not a direct reproduction of RULE.

## Implemented mechanism
An AdaBoost model with decision-stump-style feature ranking is fit on training pairs. A global feature mask is selected using validation query groups only to target candidate-set coverage. Hidden feature values are replaced with training-set medians, preserving the numeric table schema. Test data are used for final evaluation, not mask selection.

## Data and mechanism
- Input: `data/cross_platform/linksocial/pair_features.parquet`.
- Split rows: train 48,690; validation 10,431; test 10,440.
- Original pair features: 38.
- Masked features: 33.
- Retained features: 5 (13.16% of original).
- k: 2.
- Target validation candidate coverage: 0.8.
- Output: `results/evaluation/published_baselines/cross_platform_shen_rule_adaptation/pair_features_shen_rule_protected.parquet`.

Retained features: `bigrams_both_present`, `bigrams_either_present`, `picture_both_present`, `picture_either_present`, `picture_url_exact_match`.

## Attacker results
| Metric | Original test | Masked test |
|---|---:|---:|
| Accuracy | 0.9425287 | 0.6666667 |
| Balanced accuracy | 0.9167385 | 0.5000000 |
| F1 | 0.9068612 | 0.0000000 |
| ROC-AUC | 0.9686340 | 0.4991831 |
| Average precision | 0.9603230 | 0.3329123 |

The masked classifier is effectively at chance by ROC-AUC and has zero F1 at the evaluated threshold. This is a large reduction in the tested binary pair-classification task.

## Candidate-set diagnostics
- Original validation: 3,477 eligible query groups; fraction with candidate set size at least k=2 was 0.066724 (6.6724%); mean candidate-set size 1.1110.
- Masked validation: same 3,477 eligible groups; coverage 0.996549 (99.6549%); mean candidate-set size 2.9931.
- Masked test: 3,480 eligible groups; coverage 0.989080 (98.9080%); mean candidate-set size 2.9782.

Candidate-set anonymity is computed only for eligible query groups with exactly one positive pair and at least k candidates. It is not a universal anonymity guarantee for every possible query or attacker.

## Utility cost and interpretation
The adaptation masks 33 of 38 pair features, retaining only five. The privacy reduction is therefore accompanied by a severe reduction in available pairwise evidence. Do not describe this as a low-cost privacy improvement. No broad downstream utility task was measured beyond the feature-retention/candidate-group diagnostics.

The feature-mask selection used validation data to meet a candidate coverage target; the test metrics were evaluated after selection. Keep this separation clear in the methods section. Do not imply the test set was used to select the mask.

## Limitations
- Global pair-feature hiding differs from source RULE's per-profile attribute hiding.
- Candidate-set anonymity applies only to the specified eligible query groups.
- 86.84% of pair features are removed; substantial utility trade-off.
- Results apply to the LINKSOCIAL pair-classification setup and should not be generalized to open-world identity search.

## Paper-use recommendation
This is the strongest direct cross-platform baseline result among the six adaptations, but it should be framed as a high-cost feature-hiding trade-off. Report both attacker degradation and the fact that only 5/38 features remain. Avoid presenting the near-random classifier score alone.
