# AMIPO — Final Validation Closeout
## Gap 5: Generalisation and Threat-Model Validation
**Project:** AMIPO, `Version-2a`  
**Closeout status:** Bounded evaluation complete; documentation and claim reconciliation  
**Decision:** Freeze the current experimental snapshot. Do not launch another broad experiment for Gap 5.

---

## 1. Executive decision

Gap 5 is closed **as a bounded generalisation and threat-model evaluation**, not as proof of universal generalisation or resistance to every attacker knowledge level.

The existing evidence demonstrates:
- Evaluation across multiple datasets and distinct attacker architectures, with task-specific coverage.
- Adaptive retraining evaluations for selected protection settings.
- Repeated-seed evidence for selected metadata experiments.
- Substantial variation in protection effectiveness across leakage families.
- Clear examples where protection provides little benefit against a relevant attacker.

The evidence does **not** demonstrate:
- A single common task evaluated across all datasets.
- Universal cross-dataset transfer.
- White-box or parameter-aware resistance.
- Adaptive retraining resistance for every protector.
- Identity unlinkability.

This distinction is central to the paper. The strongest contribution is not that every protector succeeds; it is that protection effectiveness is heterogeneous and depends on the leakage family, attacker, protection setting, and utility cost.

## 2. Dataset and task generalisation

The project contains multiple datasets, but they support different tasks. They must not be presented as interchangeable replications of one benchmark.

| Dataset / family | Evaluation represented in the current evidence | What can be claimed | Boundary |
|---|---|---|---|
| LINKSOCIAL | Cross-platform pair verification and ranking; biography-only stylometric matching | Multiple attacker models and protected/unprotected comparisons on a common pair task | Three-candidate ranking query groups limit MAP/MRR/P@1 interpretation |
| PAN20 | Stylometric authorship evaluation | Independent stylometric corpus evaluation | Not evidence of transfer from LINKSOCIAL |
| Discord | Stylometric evaluation | A second stylometric corpus is represented | Respect its identity-split and class-distribution characteristics |
| XSiteTraj | Temporal, behavioural and multimodal evaluations | Independent evaluation of those task families on trajectory-derived data | Does not establish transfer to unrelated social-platform datasets |

### Stylometric evidence

The LINKSOCIAL biography-only experiment excludes usernames, full names, external URLs, location, picture URLs, bigrams and the precomputed 38 cross-platform features. It uses 69,561 aligned pairs with train/validation/test counts of 48,690 / 10,431 / 10,440.

Reported test F1:
- Baseline: 0.6264612
- Frozen original-trained attacker on protected biographies: 0.6246342
- Adaptive attacker trained on protected biographies: 0.6156280

This is a small reduction, not strong evidence that the biography protection blocks stylometric matching.

Separate baseline corpus results:
- Discord: 299,470 balanced test rows; macro-F1 0.81457; baseline-adjusted leakage 0.72185.
- PAN20: 4,440 test rows; macro-F1 0.78135; baseline-adjusted leakage 0.58842.

These are separate corpus results. They do not constitute a cross-dataset transfer experiment. The LINKSOCIAL biography-only protected experiment is also not directly compatible with the PAN20/Discord Phase 4 task, so no protected improvement should be attributed to those PAN20/Discord baselines.

## 3. Attacker architecture generalisation

The project uses materially different attacker families, including:
- Logistic Regression and CatBoost for pair-feature classification.
- HMM sequence attackers.
- GRU temporal attacker.
- Siamese / pairwise cross-platform matching.
- Stylometric linear classifiers using text-derived features.
- Multimodal representation and late-fusion models.
- Ranking evaluation for cross-platform retrieval.

LINKSOCIAL results illustrate architecture diversity on the same task:
- Logistic Regression test F1: 0.909945; ROC-AUC: 0.968314.
- CatBoost test F1: 0.931433; ROC-AUC: 0.978392.
- HMM forward test F1: 0.862017; ROC-AUC: 0.940237.
- HMM reverse test F1: 0.861701; ROC-AUC: 0.940082.

This supports the claim that the evaluation is not tied to a single attacker architecture. It does not mean every architecture was evaluated against every protector under identical conditions.

## 4. Attacker knowledge and adaptive evaluation

Attacker knowledge levels must be distinguished carefully:

| Knowledge level | Meaning | Evidence status |
|---|---|---|
| Black-box | Attacker observes protected outputs but does not know the transformation | Some evaluations are compatible with this framing, but do not claim a comprehensive black-box matrix |
| Transformation-aware | Attacker knows the protection method | Not systematically established across protectors |
| Adaptive | Attacker can train on protected examples | Demonstrated for selected experiments, with protocol-specific caveats |
| Parameter-aware / white-box | Attacker knows transformation configuration or parameters | Not established as a general evaluation |

### 4.1 Selected adaptive attacker suite

The Phase 8 adaptive suite uses independently trained attackers on original and protected training splits. It is therefore an adaptive-retraining comparison, not a frozen-attacker comparison.

| Evaluation | Original test F1 | Protected test F1 | Interpretation |
|---|---:|---:|---|
| Behavioural continuous | 0.84848 | 0.83670 | Small reduction of about 1.18 percentage points |
| Multimodal embeddings, CatBoost | 0.83916 | 0.67532 | Material reduction of about 16.38 percentage points |
| Unrestricted IC, LINKSOCIAL CatBoost | 0.93178 | 0.58821 | Material reduction of about 34.36 percentage points |

The unrestricted IC protected result still has recall of approximately 0.9753. Its ranking metrics also remain substantial (MAP/MRR 0.8900; P@1 0.7963, under the three-candidate query setup). The correct conclusion is reduced attacker performance with substantial residual linkage—not unlinkability.

The behavioural result is especially important because it shows that a protector can preserve much of the attacker's effectiveness after retraining on protected examples.

### 4.2 Metadata FA-LDP

The metadata report contains five seeds (11, 22, 33, 44, 55) and epsilon values 0.5, 1 and 2, with CatBoost, Logistic Regression and Random Forest results.

The report explicitly records:
- `protector_rerun: false`
- `attacker_training: false`

Consequently, this five-seed report is **not evidence of adaptive attacker retraining**. It evaluates saved model/prediction artifacts. Describe it as a repeated-seed saved-artifact evaluation, not as a white-box or adaptive-retraining result.

Mean normalized leakage:
- Baseline: 0.6800
- Epsilon 0.5: 0.05650
- Epsilon 1: 0.24489
- Epsilon 2: 0.33069

All five recorded seeds show improvement at each listed epsilon. The seeds share the dataset and split; they must not be treated as five independent populations or as independent test sets.

## 5. Temporal attacker evidence

The paired timestamp-fingerprint retrieval evaluation includes 26,905 common valid profiles and 2,458 test queries. Its invariant checks report zero violations for sequence length, record IDs and timestamp flags.

Reported MAP:
- Original-selected Energy, original arm: 0.0160196
- Original-selected Energy, protected arm: 0.0159847
- Protected-selected Wasserstein, original arm: 0.0162850
- Protected-selected Wasserstein, protected arm: 0.0164421

The differences are very small. The correct interpretation is that this evaluated temporal protection does not meaningfully prevent this particular timestamp-fingerprint retrieval attacker.

This retrieval task is **not** the Phase 4 temporal GRU task. It must be reported as a separate temporal-family proxy, not as a like-for-like GRU comparison.

## 6. Integrated Leakage Index (ILI): required qualification

The full six-family ILI report records:
- `complete_family_coverage: true`
- `strict_protocol_homogeneity: false`
- Status: `FULL_SIX_FAMILY_ILI_WITH_DISCLOSED_PROTOCOL_MIX`

The index combines family-specific protocols:
- Metadata uses the five-seed FA-LDP normalized-leakage mean.
- Temporal uses timestamp-fingerprint retrieval, not the Phase 4 temporal GRU.
- Stylometric is retained at the Phase 4 baseline in both arms because no compatible protected PAN20/Discord result is available.
- Behavioural and multimodal use matched Phase 8 adaptive predictions.
- Cross-platform uses LINKSOCIAL MAP with the XSiteTraj component held at its Phase 4 value.

Therefore, describe the ILI as an **integrated comparative index with disclosed protocol heterogeneity**. Do not describe it as a single common-attacker benchmark or as proof that every family improved.

At epsilon 1.0, the reported ILI is 78.2833 baseline and 72.2150 protected. This numerical difference must be interpreted with the stated protocol mix and component-level caveats, not as a clean homogeneous benchmark effect.

## 7. Statistical and reproducibility qualifications

The statistical validation provides useful uncertainty estimates for the experiments it covers, but the interpretation must remain bounded:
- Five-seed runs share the same dataset and split; they quantify run/training variability under that setup, not population-level dataset uncertainty.
- With five seeds, the minimum exact two-sided sign-flip p-value is 0.0625.
- The global Holm-adjusted comparisons did not yield statistically significant results (adjusted p-values reported as 1.0).
- The temporal and other task-specific comparisons are not interchangeable merely because they are summarized in one project-level report.

Report effect sizes, confidence intervals, seed counts and the unit of resampling. Do not turn non-significant results into confirmed improvements.

## 8. What Gap 5 establishes

The strongest defensible conclusions are:

1. AMIPO evaluates multiple identity-leakage families using multiple datasets and attacker architectures.
2. Selected protectors have been evaluated against attackers retrained on protected examples.
3. Repeated-seed evidence exists for selected metadata evaluations, with a fixed dataset/split caveat.
4. Protection effectiveness is heterogeneous across modalities and attacker types.
5. Some protectors materially reduce selected attacker metrics, while others provide only marginal or negligible reductions.
6. Residual identity leakage remains after protection in the evaluated settings.

## 9. What Gap 5 does not establish

Do not claim:
1. Universal cross-dataset generalisation or cross-dataset transfer.
2. Resistance to all white-box, transformation-aware or parameter-aware attackers.
3. Adaptive retraining resistance for every protector.
4. Identity unlinkability or complete anonymisation.
5. A homogeneous six-family ILI benchmark.
6. Population-level generalisation from five seeds on a shared split.
7. That every privacy improvement is statistically significant after global correction.

## 10. Paper-ready wording

### Suggested methodology statement

> We assess generalisation along dataset, attacker-architecture and attacker-training dimensions using the datasets and tasks supported by each leakage family. Because the available datasets do not share a single common task, results are reported within their respective task and dataset contexts rather than interpreted as universal cross-dataset transfer. For selected protection settings, we additionally evaluate independently trained attackers on protected training examples to measure adaptive-retraining performance.

### Suggested results statement

> Protection effectiveness is heterogeneous. Adaptive retraining produces only a small reduction for the evaluated behavioural attacker, whereas the evaluated multimodal and unrestricted cross-platform settings exhibit larger reductions in attacker F1. Nevertheless, substantial residual linkage remains, and the results do not establish unlinkability. The metadata five-seed evaluation is based on saved artifacts rather than newly trained adaptive attackers, while the temporal retrieval experiment is a distinct proxy task rather than a direct comparison with the Phase 4 GRU.

### Suggested limitations statement

> The evaluation does not establish universal cross-dataset transfer or resistance to parameter-aware white-box attackers. Dataset coverage is task-specific, and not every protector has been evaluated under every attacker knowledge assumption. Repeated seeds share fixed data splits and therefore characterize experimental variability under those splits rather than population-level uncertainty. The integrated six-family ILI combines family-specific protocols and is interpreted as a comparative summary with explicitly disclosed heterogeneity, not as a homogeneous common-attacker benchmark.

### Suggested contribution statement

> The central empirical contribution is a threat-model-aware analysis of heterogeneous identity-protection effectiveness: specialised protectors can produce markedly different privacy outcomes across leakage families, attacker architectures and utility requirements, and some protections remain ineffective against relevant adaptive or retrieval-based attacks.

## 11. Final completion status

| Workstream | Closeout status | Qualification |
|---|---|---|
| Core pipeline and attacker families | Implemented / evaluated | Dataset and task coverage differ by family |
| Protector implementations | Implemented across the project | Not every protector has a complete compatible privacy–utility matrix |
| Phase 8 privacy evaluation | Completed as documented | Preserve per-experiment protocol limitations |
| Gap 2: published-method adaptations | Completed as bounded adaptations | Do not overstate equivalence to original papers |
| Gap 3: statistical validation | Completed | Shared splits; global Holm correction not significant |
| Gap 4: downstream utility | Completed for implemented tasks | Two sequence tasks on XSiteTraj; not universal utility coverage |
| Gap 5: generalisation and threat model | Closed as bounded evaluation | No universal transfer or parameter-aware white-box claim |
| Phase 9 documentation | This closeout supplies the Gap 5 and paper-claim material | Integrate into the repository's canonical docs and README |

**Final decision:** The experimental validation programme can be treated as complete within its declared scope. AMIPO should be described as an experimentally evaluated research prototype/framework with explicit coverage and limitations—not as a universally validated anonymisation system. Remaining work is manuscript preparation, documentation integration, reproducibility packaging and submission readiness, not another broad round of experiments.

---

## 12. Recommended repository placement

Save this document as:

`docs/evaluation/GENERALISATION_AND_THREAT_MODEL_REPORT.md`

Add a short reference to it from the main README and the final methodology/results documentation. Preserve the raw JSON/CSV experiment outputs unchanged. Do not overwrite or relabel the underlying results.
