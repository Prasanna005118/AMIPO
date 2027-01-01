# AMIPO Gap 2 — Consolidated Published-Baseline Evaluation

**Status date:** 31 December 2026  
**Scope:** six published-method-inspired adaptations across stylometric, metadata, temporal, behavioural, cross-platform and multimodal identity leakage.

## 1. Executive conclusion

The six baseline implementations have been completed and executed. The evaluation evidence is **not equally complete across the six methods**. Gap 2 can be closed as an implementation-and-comparative-baseline work package if the paper explicitly preserves these evidence tiers:

| Baseline | Family | Evidence tier | What is supported |
|---|---|---|---|
| ALISON-informed | Stylometric | Evaluated, partial coverage | Text attribution diagnostics plus frozen/adaptive LINKSOCIAL cross-platform verification on a full aligned profile table; only 300 profiles were transformed. |
| Maraj-inspired | Metadata/profile | Partially evaluated | Profile generalization and group-size distribution; no compatible metadata attacker result or profile-utility distortion measurement. |
| LPA-inspired | Temporal | Evaluated | Temporal GRU attacker and sequence-feature utility diagnostics. |
| Pensa-inspired | Behavioural | Evaluated | Temporal GRU attacker and sequence-feature utility diagnostics; suppression encoded as replacement, not row deletion. |
| Shen RULE-inspired | Cross-platform | Evaluated | LINKSOCIAL pair attacker, candidate-set coverage and feature-retention cost. |
| Jaiswal & Mower Provost-inspired | Multimodal | Preliminary only | Platform utility proxy and held-out cosine-linkability diagnostic; unstable adversarial training means not confirmed comparative evidence. |

The strongest defensible conclusion is not that every published baseline was defeated by AMIPO. Rather, the adaptations expose different privacy/utility trade-offs and show why baseline evaluation must be threat- and representation-matched. Shen's adaptation strongly degrades the tested pair classifier but retains only 5 of 38 features. LPA and Pensa do not meaningfully reduce the recorded temporal attacker's performance. ALISON changes text but barely changes cross-platform linkability. Maraj and Jaiswal have important evaluation limitations.

## 2. Implementation design and reproducibility record

The implementation package is isolated under `baselines/published/`; it does not replace existing AMIPO protectors or attackers. The top-level configuration is `configs/published_baselines.yaml` (the package README references the AMIPO research-protector config for multimodal modality columns). All methods use training-derived statistics where applicable, with the explicit ALISON closed-set author split as an exception.

| Method | Implemented mechanism | Main run module |
|---|---|---|
| ALISON | Character n-gram authorship model, class-conditional feature salience, salience-guided lexical replacement; WordNet default, optional mask-fill backend | `baselines.published.stylometric.run_alison_adaptation` |
| Maraj | Training-only profile quasi-identifiers, clustering into pseudo-categories, MLP-based generalization group prediction | `baselines.published.metadata.run_maraj_generalization` |
| LPA | Training-only spatial-cell identity support; rare cells generalized to nearest training-supported cells meeting k | `baselines.published.temporal.run_lpa_trajectory` |
| Pensa | Quantize event vectors into training-derived symbols; count contiguous patterns (configured pattern lengths 2–4); replace events in low-support patterns | `baselines.published.behavioural.run_pensa_sequence_kanon` |
| Shen RULE | AdaBoost decision-stump feature ranking; choose global pair-feature mask using validation query groups; replace hidden values with training medians | `baselines.published.cross_platform.run_shen_rule_adaptation` |
| Jaiswal | Separate modality encoders, fused embedding, platform utility head and identity adversary with gradient reversal | `baselines.published.multimodal.run_jaiswal_adversarial_privacy` |

Package-level run commands (from the project root):

```fish
python -m baselines.published.stylometric.run_alison_adaptation
python -m baselines.published.metadata.run_maraj_generalization
python -m baselines.published.temporal.run_lpa_trajectory
python -m baselines.published.behavioural.run_pensa_sequence_kanon
python -m baselines.published.cross_platform.run_shen_rule_adaptation
python -m baselines.published.multimodal.run_jaiswal_adversarial_privacy
```

Each script writes a protected artifact and `report.json` under its own directory in `results/evaluation/published_baselines/`. The baseline scripts do not automatically run the AMIPO attackers; matched downstream evaluation is a separate step. The package dependency file is `requirements-published-baselines.txt`.



### LINKSOCIAL
- 23,187 profiles; 7,729 identities in the Maraj report's training-derived population accounting.
- Pair table: 69,561 pairs; labels 46,374 negative and 23,187 positive; 38 numeric features.
- Pair split: train 48,690, validation 10,431, test 10,440.
- The existing LINKSOCIAL benchmark uses three candidates per query group (one positive, two negatives) where ranking metrics are reported. It is a sampled three-candidate benchmark, not open-world search.

### XSiteTraj
- Sequence table: 26,913 trajectories; 18,849 train; 2,012,556 events.
- Correct feature schema established after an earlier erroneous assumption: each event vector has **8 dimensions**, with variable sequence length. Each row's `features` is a variable-length sequence of 8D event vectors.
- The temporal attacker was evaluated on original, LPA and Pensa outputs under the same recorded 12-epoch protocol.

### Multimodal XSiteTraj feature table
- 27,607 rows; train 19,334, validation 4,181, test 4,092.
- 14,104 training identities; three platform classes: Facebook, Foursquare and Twitter.
- Jaiswal-inspired output is a 32D representation.

## 3. Consolidated results

### 3.1 ALISON-informed stylometric adaptation
The CPU-friendly WordNet adaptation changed 56.67% of selected bios (59% of test bios); mean text length increased from 139.73 to 149.50. Frozen closed-set author attribution accuracy changed from 0.66 to 0.63 on the method-specific 100-author sample. In the separate full-population LINKSOCIAL verification evaluation, only 300 profiles had transformed bios; the remaining 22,887 were unchanged. Baseline ROC-AUC/F1 were 0.8074618/0.6293646. Frozen protected ROC-AUC/F1 were 0.8065619/0.6286533. Adaptive protected ROC-AUC/F1 were 0.8071820/0.6260380. These changes are negligible and do not support a claim of meaningful cross-platform linkability protection.

### 3.2 Maraj-inspired metadata/profile generalization
The adaptation generated 64 training-derived clusters from 16,230 training rows and assigned 23,187 profiles. The reported overall distinct-identity counts per group had n=64, mean 359.5, median 259, min 34, max 1,548; no overall group fell below k=5. However, split-specific counts included a test group of size 4 and two validation groups below 5 (minimum 1). Training-assigned group-size metadata had min 24. This is not a formal global k-anonymity proof. A profile-level utility distortion measurement and a compatible metadata attacker comparison were not completed. Do not describe Maraj as a complete privacy–utility result.

### 3.3 LPA-inspired temporal adaptation
The partial LPA mechanism used a 0.01-degree grid and k=5 distinct training identities per cell. It processed 26,913 trajectories and 2,012,556 events; 217,008 events (10.7827%) were generalized. It does not implement the paper's complete TP-tree, trajectory splitting or dummy-trajectory generation mechanism. Temporal GRU test metrics were: accuracy 0.8494, precision 0.8234, recall 0.8896, F1 0.8552, ROC-AUC 0.9160, compared with original accuracy 0.8421, precision 0.8186, recall 0.8791, F1 0.8477, ROC-AUC 0.9132. Thus attacker performance slightly increased rather than decreased; no privacy improvement is demonstrated under this attacker.

Corrected 8D sequence utility comparison: 26,913 matched sequences; no sequence-length mismatches; 2,012,556 events on both sides; aligned-event MAE 0.010249, RMSE 0.163861; 20.4227% of aligned events had at least one changed feature. Per-dimension Wasserstein distances: [0.005231, 0.007626, 0, 0, 0, 0, 0, 0.022996]. Trajectory-mean feature MAE 0.008017, RMSE 0.054754. These are feature-space diagnostics, not proof that all downstream mobility utility is preserved.

### 3.4 Pensa-inspired behavioural sequence k-anonymization
The adaptation quantized 8D event vectors into 32 symbols, checked 84,466 patterns, identified 63,439 rare patterns and 131,109 rare-pattern hits. It recorded 249,359 of 2,012,556 events as suppressed (12.3902%), replacing them with frequent training centroids. The output retains sequence positions/lengths; therefore, the reported event suppression is a representation replacement count, **not a reduction in stored event rows**. The temporal GRU test metrics were accuracy 0.8421, precision 0.8176, recall 0.8807, F1 0.8480, ROC-AUC 0.9126, essentially the same as original (F1 0.8477, ROC-AUC 0.9132). No meaningful privacy reduction is shown.

Corrected 8D utility comparison: 26,913 matched sequences; no length mismatches; 2,012,556 events on both sides; aligned-event MAE 0.954216, RMSE 8.58652; changed-event fraction 12.3902%, consistent with the recorded suppression fraction. Per-dimension Wasserstein distances: [1.150816, 5.51084, 0.080878, 0.067585, 0.080009, 0.077503, 0.322045, 0.344051]. Trajectory-mean feature MAE 0.571131, RMSE 3.105747. Raw MAE/RMSE are scale-sensitive and should not be compared directly across feature dimensions or directly against LPA without normalization. The unchanged event count is not evidence that no suppression occurred; suppression is encoded through replacement.

### 3.5 Shen RULE-inspired cross-platform feature hiding
The adaptation selected 33 features for masking and retained 5/38: `bigrams_both_present`, `bigrams_either_present`, `picture_both_present`, `picture_either_present`, `picture_url_exact_match`. On test data, original attacker metrics were accuracy 0.9425, balanced accuracy 0.9167, F1 0.9069, ROC-AUC 0.9686, AP 0.9603. Masked metrics were accuracy 0.6667, balanced accuracy 0.5000, F1 0, ROC-AUC 0.4992, AP 0.3329. Masked candidate-set coverage at least k=2 was 98.908% on test, with mean candidate-set size 2.978; original validation coverage was 6.672%, while masked validation coverage was 99.655%. This is a large reduction for the tested binary pair classifier, but it is achieved by removing 86.84% of the features. The result is an adaptation of RULE: it globally masks pairwise comparison features, whereas the source method hides per-profile attributes under a different threat model. Candidate anonymity is conditional on eligible query groups with exactly one positive and at least k candidates.

### 3.6 Jaiswal & Mower Provost-inspired multimodal representation
The adaptation created 32D embeddings from temporal, spatial, mobility and activity feature blocks. Platform classification test accuracy was 0.7380 (train 0.7576, validation 0.7589). Held-out cosine-linkability proxy AUC changed from 0.5429 on original representations to 0.4711 on privacy embeddings; AP changed from 0.5534 to 0.4826, using 1,232 positive and 1,232 negative pairs. However, the training loss became unstable/exploded in later epochs (recorded spikes around epochs 29–30). Further, the source paper's private attribute was gender and utility task emotion recognition; this adaptation changed the private target to identity and utility proxy to platform classification. The cosine proxy is not comparable to LINKSOCIAL MAP/MRR or pair-classification metrics. Treat these results as preliminary, not a confirmed baseline win.

## 4. Threat-model and comparability rules

1. **Do not combine metrics across families.** Stylometric authorship, profile group sizes, temporal GRU verification, LINKSOCIAL pair classification and multimodal cosine similarity are different tasks.
2. **Keep frozen and adaptive attackers separate.** Frozen tests transfer a previously trained attacker; adaptive tests retrain on protected data. They answer different questions.
3. **Preserve split and identity alignment.** The ALISON full-table merge was necessary because the original transformed artifact contained only a 300-profile subset. The full aligned table contains only partial transformation coverage.
4. **Do not equate perturbation magnitude with utility.** Feature change, event replacement, text length, group size and downstream task performance are different quantities.
5. **Do not claim formal anonymity without a formal guarantee.** Maraj and LPA group/cell thresholds are empirical adaptation diagnostics, not proofs of global k-anonymity.
6. **Do not present Jaiswal as confirmed.** The training instability and proxy task mismatch must be explicit.
7. **No global utility score.** Preserve per-family diagnostics and describe their units and scales.

## 5. Implementation failures and corrections worth preserving

- ALISON: initial use of an unsupported `n_jobs` argument in LogisticRegression caused a run failure; removing it fixed execution. A deprecated-parameter FutureWarning was non-fatal. The first attempt to use the subset artifact directly in the LINKSOCIAL evaluator failed because the evaluator correctly required original/protected identity and split alignment. The fix merged transformed bios by `profile_file` into a full original profile table, leaving all other rows/metadata intact. Report the 300-profile coverage explicitly.
- Maraj: pandas string columns were not recognized by an `dtype == object` check. The implementation was corrected to use `is_object_dtype`/`is_string_dtype`. The output's actual group field is `maraj_generalized_group`; earlier assumptions about a generic `generalized_group` name were wrong.
- Temporal utility: an early diagnostic incorrectly assumed 10 features per event. The corrected schema inspection established variable-length sequences of 8D vectors. The corrected MAE/RMSE/Wasserstein results in this report supersede any earlier 10D reshape-based outputs.
- Pensa: event suppression does not shorten the sequence table; replacement is reflected in feature values. Do not confuse unchanged row/event counts with absence of suppression.
- Jaiswal: late-epoch training loss spikes undermine reliability; retain as preliminary and do not make a positive privacy claim.

## 6. Publication-ready framing

Suggested wording:

> We implemented six adaptations of published privacy-preserving approaches as family-specific reference baselines. Because the source methods operate on different data representations and threat models, we did not treat them as a single homogeneous benchmark. Each adaptation was evaluated only with compatible attacker and utility diagnostics. The resulting evidence is heterogeneous: the RULE-inspired feature-hiding adaptation substantially reduced LINKSOCIAL pair-classifier performance at the cost of retaining only five of 38 features; the LPA- and Pensa-inspired sequence adaptations did not materially reduce the evaluated temporal attacker's performance; the ALISON-informed lexical adaptation changed text but produced negligible cross-platform linkability change. The profile-generalization and multimodal adaptations are reported with explicit evaluation limitations.

Avoid statements such as “AMIPO outperforms all six state-of-the-art methods,” “all baselines were evaluated under one common protocol,” “k-anonymity was guaranteed,” or “the multimodal baseline conclusively prevents identity linkage.”

## 7. Closure decision and remaining paper work

**Gap 2 implementation: complete. Gap 2 evaluation: complete only with qualified/partial evidence tiers.** No additional implementation or model rerun is required to close the work package in its current scope. Before submission, the manuscript should:
- cite each source paper and label every adaptation as non-reproduction;
- present the table of evidence tiers and task-specific results;
- include limitations next to each result, not hidden only in an appendix;
- avoid a cross-family ranking or aggregate score;
- keep Maraj utility and attacker evaluation marked as not measured;
- keep Jaiswal preliminary and exclude it from confirmed quantitative claims;
- disclose ALISON's 300-profile transformation coverage and Shen's severe feature-retention cost.

## 8. Artifact paths

All adaptation code and configuration are under `baselines/published/` and `configs/published_baselines.yaml`. Expected generated output directory is `results/evaluation/published_baselines/`, with one subdirectory per baseline and a `report.json` in each. Evaluation artifacts include `linkability_evaluation.json` for ALISON and the recorded temporal attacker outputs for original/LPA/Pensa. Preserve raw reports and predictions alongside this narrative report when assembling the paper's reproducibility bundle.
