# AMIPO --- Complete Project Documentation

**Project:** AMIPO\
**Document version:** 1.0\
**Documentation date:** 30 November 2026\
**Implementation workspace:** `Version-2/`\
**Status:** Real-data preparation completed for the current datasets;
attacker implementation is the next development stage.

------------------------------------------------------------------------

## 1. Project overview

AMIPO is a privacy evaluation framework intended to measure how much
information an adversary can recover or link from user data, and how
privacy protectors change both attacker success and legitimate data
utility.

The framework is designed around multiple attacker capabilities rather
than a single classifier. The attacker suite covers stylometric,
metadata, temporal, behavioural, cross-platform, and multimodal signals.
Protectors are evaluated against the same attacker suite, and their
effects are assessed centrally.

The project has evolved from a synthetic-data prototype into a real-data
evaluation pipeline. The synthetic dataset remains useful for testing
pipeline mechanics, but it is not treated as evidence of real-world
privacy protection.

### Core objectives

1.  Implement a reproducible collection of attackers with distinct
    capabilities.
2.  Evaluate each attacker on data appropriate to its modality and task.
3.  Aggregate attacker performance into a cumulative Identity Leakage
    Index (ILI).
4.  Evaluate privacy protectors against the same attacker suite.
5.  Measure both privacy improvement and retained utility.
6.  Keep the experiment pipeline reproducible, modular, and suitable for
    independent execution.

------------------------------------------------------------------------

## 2. Architectural decisions

### 2.1 Rejected architecture: one pipeline per attacker/protector

An earlier design expanded the work into approximately 14 phases and
repeated too much of the pipeline for individual attackers and
protectors. This was rejected as unnecessarily fragmented and difficult
to maintain.

### 2.2 Accepted architecture

The accepted design is:

-   Run shared data preparation and validation once.
-   Implement each attacker as an independent class.
-   Keep attacker initialization, attack execution, and
    attacker-specific evaluation together.
-   Use one central evaluator to collect attacker outputs and calculate
    ILI.
-   Implement each protector as an independent class.
-   Use a central safety/utility evaluator to assess protector outcomes.
-   Reuse the same prepared datasets, split definitions, and evaluation
    protocol across experiments.

The intended attacker interface is conceptually:

``` python
class Attacker:
    def __init__(self, config, ...):
        ...

    def attack(self, data, ...):
        ...

    def evaluate(self, predictions, labels, ...):
        ...
```

This is an architectural contract, not a requirement that every model
have identical internal logic. Sequence models, pair classifiers, and
ranking/linkage models will necessarily have different input and
prediction structures.

### 2.3 Design principles

-   **Modularity:** each attacker and protector is independently
    replaceable.
-   **Shared preparation:** do not repeat data ingestion, splitting, or
    feature extraction per model.
-   **Dataset-specific handling:** do not force fundamentally different
    datasets through one generic representation.
-   **Split safety:** preserve the source dataset's split protocol and
    prevent identity leakage where the dataset supports
    identity-disjoint splits.
-   **Reproducibility:** preserve raw sources, preprocessing code,
    schemas, manifests, and generated model-ready data.
-   **No silent data deletion:** questionable records are documented and
    flagged rather than removed without evidence.
-   **Comparable evaluation:** all protectors are evaluated against the
    same defined attacker suite and evaluation population.

------------------------------------------------------------------------

## 3. New development pipeline and phase breakdown

The following phase numbering formalizes the accepted simplified
development order. It is not the rejected 14-phase plan. Shared data
preparation is performed once; attackers and protectors consume the
prepared outputs.

### Phase 0 --- Project foundation and configuration

**Purpose:** establish a reproducible project environment.

Responsibilities:

-   Maintain a single project configuration (`config.yaml`).
-   Keep dependencies and environment setup reproducible.
-   Define common paths, random seeds, logging, and output locations.
-   Keep source data separate from generated/model-ready data.
-   Preserve the project structure and avoid unnecessary pipeline
    fragmentation.

**Deliverable:** configured `Version-2/` workspace.

### Phase 1 --- Dataset registry and dataset-specific loaders

**Purpose:** provide explicit, validated access to each dataset family.

Responsibilities:

-   Register each dataset's path, schema, task, representation, label
    column, split column, and identity/split properties.
-   Load pair datasets in batches where necessary.
-   Exclude identifiers, labels, split names, and other non-feature
    metadata from model inputs.
-   Preserve metadata separately for evaluation and traceability.
-   Validate expected splits and feature columns.

The existing registry/loader work establishes the pattern.
Dataset-specific sequence loading will be added for GRU/HMM inputs
rather than treating sequence tables as ordinary pair-feature tables.

**Deliverable:** stable dataset interfaces with split-specific train,
validation, and test data.

### Phase 2 --- Shared data preparation and validation

**Purpose:** complete preprocessing once and reuse it across attackers.

Responsibilities:

-   Load and preserve source datasets.
-   Build task-appropriate feature and pair representations.
-   Validate labels, missing values, feature values, duplicate IDs, and
    split integrity.
-   Preserve schemas and manifests.
-   Build event-level sequences for temporal/behavioural models.
-   Record known limitations and unresolved data-quality issues.

The earlier data-preparation work is reused. It is not repeated
separately for each attacker.

**Deliverable:** prepared datasets and documented validation results.

### Phase 3 --- Attacker suite

Implement six independent attacker classes:

1.  Stylometric attacker --- Linear SVM.
2.  Metadata attacker --- CatBoost, with Logistic Regression and Random
    Forest baselines.
3.  Temporal attacker --- GRU.
4.  Behavioural attacker --- HMM.
5.  Cross-platform attacker --- Siamese neural network.
6.  Multimodal attacker --- multi-branch MLP with late fusion.

Each attacker owns its model-specific input preparation, fitting,
prediction/attack procedure, and task-specific metrics. Shared concerns
such as configuration, result format, and logging should remain
consistent.

**Deliverable:** six independently runnable attackers and saved
predictions/metrics.

### Phase 4 --- Central attacker evaluation and ILI

**Purpose:** turn the individual attacker results into a consistent
privacy-risk evaluation.

Responsibilities:

-   Collect attacker outputs in a common result format.
-   Calculate task-specific performance metrics.
-   Compare each attacker with its appropriate prior-only baseline.
-   Calculate baseline-adjusted leakage.
-   Calculate the cumulative ILI.
-   Preserve individual attacker scores alongside the aggregate score.

The central evaluator should not force ranking tasks and binary
classification tasks to use the same raw metric.

**Deliverable:** attacker score report and ILI result.

### Phase 5 --- Protector suite

**Purpose:** implement privacy transformations independently from the
attackers.

Responsibilities:

-   Implement each protector as its own class.
-   Separate text-oriented protectors from non-text protectors where
    their transformations differ.
-   Define protector configuration and transformation interfaces.
-   Record exactly what data/features each protector changes.
-   Preserve a link between original and protected experimental inputs.

The protector inventory and exact algorithms remain to be finalized in
the implementation/research stage. The architecture is accepted; this
document does not claim that every protector has already been selected
or implemented.

**Deliverable:** independently runnable protector implementations.

### Phase 6 --- Safety and utility evaluation

**Purpose:** evaluate whether protection reduces leakage without making
the data unusable.

Responsibilities:

-   Re-run the attacker suite on protected outputs.
-   Recalculate attacker-specific scores and ILI.
-   Measure retained task utility using metrics appropriate to the
    downstream task.
-   Check for invalid outputs, excessive information loss, and
    unintended side effects.
-   Compare protected and unprotected conditions.

**Deliverable:** privacy-versus-utility report for each protector and
configuration.

### Phase 7 --- Experiment orchestration and adaptive evaluation

**Purpose:** make experiments repeatable and support adaptive
attacker/protector comparisons.

Responsibilities:

-   Define experiment configurations.
-   Run baseline and protected conditions consistently.
-   Store model configurations, random seeds, predictions, metrics, and
    logs.
-   Support the adaptive attacker pool already prototyped in the earlier
    project.
-   Keep the orchestration layer separate from attacker and protector
    internals.

The adaptive planner's final policy and optimization strategy are not
yet fixed. It should be added without duplicating the core attacker,
evaluator, or protector logic.

**Deliverable:** repeatable experiment runner and experiment records.

### Phase 8 --- Tests, reporting, and reproducibility

**Purpose:** ensure that the framework can be independently rerun and
inspected.

Responsibilities:

-   Unit-test attacker and protector interfaces.
-   Test data loading, split integrity, and metric calculations.
-   Test ILI calculations against known examples.
-   Validate saved outputs and model reloads.
-   Document commands, dependencies, data provenance, and limitations.
-   Package the project with the source data and required artifacts,
    subject to dataset redistribution permissions.

**Deliverable:** tested, documented, reproducible AMIPO release.

------------------------------------------------------------------------

## 4. Dataset inventory

The project uses several real dataset families because no single dataset
covers all attacker modalities. Their tasks and split guarantees differ;
results should be interpreted per dataset and task.

### 4.1 Synthetic prototype dataset

**Purpose:** pipeline and integration testing only.

Known characteristics from the original prototype:

-   240 synthetic records.
-   12 synthetic users.
-   2 platforms.
-   1,797 multimodal features.
-   Normalized record fields included `user_id`, `text`, `timestamp`,
    `platform`, `metadata`, `interaction`, and `behavior`.

The loader supported CSV, JSON, JSONL, and DataFrame inputs. Initial
Phase-1 validation and tests passed.

**Decision:** retain synthetic data for testing framework mechanics, but
do not use its performance as real-world privacy evidence.

### 4.2 PAN20 authorship verification

**Source:** PAN 2020 authorship verification training-small dataset.

**Task:** determine whether two text samples were written by the same
author.

**Prepared representation:**

-   Pair-level stylometric features.
-   620 numeric features.
-   52,590 rows retained after processing.
-   11,449 rows excluded during the earlier preparation process.
-   Labels and pair IDs validated.
-   No missing/non-finite feature values.
-   No constant features.
-   No duplicate pair IDs.
-   No pair IDs shared across splits.
-   No author overlap across splits.
-   No exact feature/label matches found.

**Split distribution:**

  Split           Total   Positive (same author)   Negative
  ------------ -------- ------------------------ ----------
  Train          31,964                   19,730     12,234
  Validation      4,737                    4,175        562
  Test            4,440                    3,918        522

The class proportions differ substantially across splits. A
class-conditional drift audit was therefore performed. No feature had
standardized mean difference (SMD) of 0.5 or greater for either class in
validation or test. Some class-conditional variance-ratio flags
remained, but the evidence did not justify filtering or repartitioning
the data.

**Decision:** retain the prepared dataset and existing splits. Report
the split imbalance and remaining variance-ratio observations. Negative
pairs should be interpreted according to the source's
pair-generation/ground-truth process; statistical validation alone does
not prove every negative is semantically correct.

**Primary attacker:** stylometric Linear SVM.

### 4.3 Discord authorship verification

**Source:** `trentmkelly/authorship-attribution-data` Hugging Face
Parquet shards (0, 1, and 2).

**Task:** same-author versus different-author comparison using Discord
message groups.

**Prepared representation:**

-   2,000,000 pair rows.
-   687 columns total.
-   680 numeric model features.
-   10 messages per text group, separated by `<sep>`.
-   Pair features are constructed from groups A and B, with
    absolute-difference and element-wise-product transformations.
-   The `comparison_type` field perfectly determines the label and is
    excluded from model features.

**Split distribution:**

  Split              Total   Positive   Negative
  ------------ ----------- ---------- ----------
  Train          1,400,436    700,218    700,218
  Validation       300,094    150,047    150,047
  Test             299,470    149,735    149,735

**Validation findings:**

-   No missing/non-finite feature values.
-   No constant features.
-   No exact feature/label matches.
-   Record IDs do not overlap across splits.
-   The split is record-disjoint, not author-disjoint; author identity
    separation is not guaranteed.
-   34 exact duplicate feature-vector groups were found, with 1,938
    extra occurrences; 29 groups cross split boundaries. All groups have
    positive labels and no conflicting labels.
-   The duplicate vectors were hash-checked; no hash collisions were
    found.
-   Some source message groups contain numeric-looking or mixed text.
    Inspection showed that numeric content can be legitimate messages.
    The ingestion and feature-building scripts preserve source strings
    and do not convert them to message lengths.

**Decision:** do not automatically delete numeric-looking records or
duplicate feature vectors. Their origin/meaning is not sufficiently
established to justify destructive filtering. Preserve this as a dataset
limitation and investigate only if it materially affects attacker
results.

**Primary attacker:** stylometric Linear SVM.

### 4.4 XSiteTraj

**Source:** XSiteTraj v1.0.0, containing location records from Facebook,
Foursquare, and Twitter.

**Tasks supported:**

-   Cross-platform identity linkage.
-   Temporal sequence modelling.
-   Behavioural/mobility modelling.
-   Multimodal experiments using identity links, modality masks, and
    extracted features.

**Raw/processed event records:**

-   2,055,083 event records.
-   Facebook: 312,574.
-   Foursquare: 240,081.
-   Twitter: 1,502,428.
-   Event fields include record ID, source dataset, platform, source
    user ID, unified user ID, source record ID, timestamp, POI,
    latitude, and longitude.
-   No missing timestamps, POIs, or coordinates were found in the
    audited records.
-   Coordinates were within legal latitude/longitude ranges.
-   Events are not guaranteed to be stored in chronological order;
    sequence preparation sorts within identity/platform.

**Existing aggregate features:**

-   27,607 identity-platform feature rows.
-   Feature schema describes 51 per-user/platform features, including
    record counts, active days, activity span, inter-event statistics,
    hour/weekday patterns, spatial-cell statistics, entropy, revisits,
    radius of gyration, and movement distances.
-   Raw coordinates and POI names are not exported into the aggregate
    feature table.
-   Pair-level cross-platform feature table contains 51,474 rows and 209
    columns (including identifiers/labels/split metadata; the model
    feature count is lower).

**Cross-platform pair splits:**

  Split                Rows    Positive     Negative
  ------------ ------------ ----------- ------------
  Train              35,970       5,995       29,975
  Validation          8,112       1,352        6,760
  Test                7,392       1,232        6,160
  **Total**      **51,474**   **8,579**   **42,895**

The identity-disjoint audit found 19,455 unique identities and zero
identities appearing in multiple splits. This is an important
split-safety property for the cross-platform task.

**Primary attacker:** Siamese neural network.

### 4.5 GitHub--Mastodon account metadata pairs

**Source and construction:** public GitHub profile metadata and Mastodon
account metadata collected through the AMIPO `RealWorldData` mining
scripts. GitHub profiles were used to discover Mastodon
links/candidates; targeted resolution and metadata enrichment produced
account metadata used for pair features.

**Prepared representation:**

-   383 pair rows.
-   37 numeric features.
-   No missing values in the prepared model table.
-   Train: 269 rows (45 positive, 224 negative).
-   Validation: 60 rows (10 positive, 50 negative).
-   Test: 54 rows (9 positive, 45 negative).
-   Total: 64 positive and 319 negative candidate pairs.

The negative examples are unverified negative candidates, not
necessarily confirmed non-matches. Positive counts are small, so model
performance will have substantial uncertainty.

**Decision:** use this dataset as a small exploratory metadata-linkage
benchmark. Do not present it as a large or definitive benchmark. Report
confidence intervals and class-sensitive metrics; avoid overclaiming
from a small test set.

**Primary attacker:** CatBoost, compared against Logistic Regression and
Random Forest baselines.

### 4.6 Dataset-to-attacker mapping

  -----------------------------------------------------------------------
  Attacker                Dataset(s)              Task
  ----------------------- ----------------------- -----------------------
  Stylometric             PAN20, Discord          Same-author
                                                  verification

  Metadata                GitHub--Mastodon pairs  Account identity
                                                  linkage

  Temporal                XSiteTraj event         Identity/behaviour
                          sequences               inference from ordered
                                                  events

  Behavioural             XSiteTraj event         Mobility-pattern
                          sequences               profiling and linkage

  Cross-platform          XSiteTraj identity      Link identities across
                          pairs                   platforms

  Multimodal              XSiteTraj identity      Combine complementary
                          links, modality masks,  modalities
                          and features; synthetic 
                          prototype for pipeline  
                          tests                   
  -----------------------------------------------------------------------

Dataset-specific limitations must be carried into the results. These
datasets are not interchangeable and do not all measure the same
prediction task.

------------------------------------------------------------------------

## 5. Data processing and validation decisions

### 5.1 Source preservation and project layout

The original `RealWorldData` tree was copied into
`Version-2/data/source/RealWorldData/`. Model-ready copies were placed
in modality-specific directories.

Relevant layout:

``` text
Version-2/
├── attackers/
│   ├── behavioural/
│   ├── cross_platform/
│   ├── metadata/
│   ├── multimodal/
│   ├── stylometric/
│   └── temporal/
├── data/
│   ├── behavioural/
│   ├── cross_platform/
│   ├── metadata/
│   ├── multimodal/
│   ├── sequences/
│   ├── source/RealWorldData/
│   ├── stylometric/
│   ├── temporal/
│   ├── dataset_manifest.csv
│   ├── dataset_manifest.json
│   ├── dataset_registry.py
│   └── unified_loader.py
├── evaluation/
├── experiments/configs/
├── protectors/
├── results/
│   ├── audits/
│   ├── logs/
│   ├── metrics/
│   ├── models/
│   └── plots/
├── scripts/
├── tests/
└── utils/
```

The source tree is retained for provenance and reproducibility.
Model-ready copies are retained for straightforward loading. Symlink
checks found no remaining symlinks in the copied data tree.

### 5.2 Stylometric feature processing

PAN20 and Discord are represented as pairwise feature vectors. The pair
transformations encode:

-   Features from side A.
-   Features from side B.
-   Absolute difference between corresponding features.
-   Element-wise product of corresponding features.

The model loader must exclude pair identifiers, author identifiers,
labels, split columns, and known label proxies. The Discord
`comparison_type` column is an explicit example of a label proxy and
must not enter model training.

### 5.3 Metadata processing

GitHub and Mastodon profile fields were normalized and converted into
pair-comparison features, including:

-   Display-name and name similarity.
-   Bio similarity and normalized bio lengths.
-   Website-domain overlap and Jaccard similarity.
-   External-domain counts.
-   Profile/account age and update recency.
-   Status activity rates.
-   Verified profile-field counts.

Missing dates were represented with explicit sentinel values and
corresponding presence flags. Original collection files were not
modified by enrichment.

### 5.4 XSiteTraj pair processing

The XSiteTraj feature pipeline derives per-identity/platform aggregate
temporal and spatial statistics and constructs pair features for
cross-platform comparison. The feature schema records 0.01-degree
spatial resolution, random seed 42, 70/15/15 split ratios, and grouping
by `unified_user_id`.

The pair split is identity-disjoint. The identity links, masks, and
source records are preserved separately for other attacker modalities.

### 5.5 Temporal sequence preparation

The event-level `xsitetraj_records.parquet` is used for sequence
modelling. The aggregate feature table is not treated as a sequence.

Sequence preparation:

1.  Builds a mapping from `identity_a` and `identity_b` in the existing
    pair table to the already-assigned split.
2.  Verifies that an identity does not occur in multiple splits.
3.  Excludes records whose identities have no assigned split; it does
    not randomly assign them to a new split.
4.  Groups events by `unified_user_id` and platform.
5.  Sorts events chronologically.
6.  Derives temporal and movement features.
7.  Saves separate GRU and HMM sequence representations.

**Unassigned records:** 42,527 records belonging to 694 identities had
no existing split assignment and were excluded from the prepared
temporal sequences. They remain in the original source data.

**Sequence statistics:**

-   26,913 identity-platform sequences.
-   Train: 18,849.
-   Validation: 4,090.
-   Test: 3,974.
-   Mean sequence length: 74.78 events.
-   Median: 34 events.
-   25th percentile: 18.
-   75th percentile: 85.
-   Minimum: 10.
-   Maximum: 807.

All 26,913 sequences contain at least 10 events.

#### GRU representation

Output: `data/sequences/xsitetraj_gru.parquet`

Eight continuous features per event:

1.  Latitude.
2.  Longitude.
3.  Hour sine encoding.
4.  Hour cosine encoding.
5.  Weekday sine encoding.
6.  Weekday cosine encoding.
7.  Log-transformed inter-event gap.
8.  Log-transformed movement distance.

Sequences retain identity, platform, split, length, record IDs,
timestamps, and timestamp flags.

Normalization is intentionally deferred to model training. Any scaler
must be fitted on training data only and then applied to validation/test
data.

#### HMM representation

Output: `data/sequences/xsitetraj_hmm.parquet`

The current prepared observation representation combines three
discretized event properties:

-   Time-of-day: four bins.
-   Inter-event gap: four bins.
-   Movement distance: four bins.

The gap and distance quantile boundaries are derived from training
events only. Their combination yields 64 possible discrete observations:

\[ 4 `\times 4`{=tex} `\times 4`{=tex} = 64 \]

This is a prepared observation encoding, not yet a trained HMM. The
HMM's state structure, number of hidden states, fitting procedure, and
sequence-comparison/linkage strategy must be specified during attacker
implementation.

#### Timestamp anomalies

The audit identified 169 suspicious events:

-   150 Facebook events dated before 2010.
-   19 Foursquare events dated in 2008.

Foursquare 2009 events were inspected and retained as historically
plausible. Twitter dates showed no identified anomaly in the audited
range.

The 169 suspicious events are flagged in the sequence outputs; they are
**not silently deleted**. The original data and timestamps remain
unchanged. The exact interpretation of the Facebook dates and Foursquare
2008 records remains a documented data-quality limitation.

### 5.6 Important split and leakage constraints

-   PAN20: author-disjoint split.
-   Discord: record-disjoint split only; author-disjointness is not
    guaranteed.
-   XSiteTraj cross-platform pairs: identity-disjoint split.
-   XSiteTraj temporal sequences: inherit the existing identity split;
    unassigned identities are excluded rather than randomly reassigned.
-   Metadata pairs: use the existing prepared split; its
    identity-disjointness should not be claimed unless separately
    established.

All learned preprocessing operations (scaling, feature selection,
quantile boundaries, calibration, threshold selection, and
hyperparameter selection) must be fitted/tuned using training/validation
data only. The test set is reserved for final evaluation.

------------------------------------------------------------------------

## 6. Attacker model selection and rationale

The original prototype used Logistic Regression broadly. That was useful
for establishing a working baseline, but a single model family does not
adequately represent six different attacker modalities.

The current model choices are modality-specific. The supporting papers
establish that the model families are suitable or relevant to the task;
they do not prove that the selected configuration is optimal for AMIPO.
The choices remain hypotheses to be tested empirically on the prepared
datasets.

### 6.1 Stylometric attacker --- Linear SVM

**Selected model:** Linear Support Vector Machine.

**Input:** pairwise stylometric features from PAN20 and Discord.

**Rationale:**

-   Stylometric feature vectors are high-dimensional and often sparse or
    weakly informative individually.
-   A linear SVM is a strong, computationally practical classifier for
    high-dimensional text representations.
-   The large PAN20 and Discord pair datasets make a linear model a
    sensible first serious baseline.
-   It is easier to train and interpret than a large neural text model,
    while still providing a strong classical attacker.

**Research support:**

-   Joachims (1998), *Text Categorization with Support Vector Machines:
    Learning with Many Relevant Features*, directly studies why SVMs are
    suitable for high-dimensional text classification.
-   Tyo, Dhingra, and Lipton (2023), *VALLA*, evaluates authorship
    attribution and verification methods across multiple datasets. Their
    findings show that traditional n-gram methods remain competitive on
    several attribution tasks and emphasize consistent splits and
    evaluation.

**Implementation notes:** use a training-fitted preprocessing pipeline.
Standardization is appropriate for numeric feature vectors; if raw
sparse n-gram features are added later, use a suitable sparse-text
pipeline. Calibrate scores only if probability outputs are required.

### 6.2 Metadata attacker --- CatBoost

**Selected model:** CatBoost.

**Baselines:** Logistic Regression and Random Forest.

**Input:** GitHub--Mastodon pair-comparison metadata features.

**Rationale:**

-   The metadata table is small and tabular.
-   Its features are heterogeneous: similarities, counts, ratios,
    missingness indicators, and account-activity measures.
-   Gradient-boosted trees can model nonlinear interactions and
    thresholds without requiring a large neural network.
-   CatBoost is a strong tabular candidate, but the dataset is small and
    imbalanced; comparison with simpler baselines is essential.

**Research support:**

-   Prokhorenkova et al. (2018), *CatBoost: Unbiased Boosting with
    Categorical Features*, introduces ordered boosting and
    categorical-feature processing and addresses prediction shift/target
    leakage in boosting.

**Implementation notes:** the current 383-row dataset is too small to
assume CatBoost will outperform simpler models. Use validation-based
tuning, class-aware metrics, and uncertainty estimates. The negative
pairs are unverified candidates and this must be stated in results.

### 6.3 Temporal attacker --- GRU

**Selected model:** Gated Recurrent Unit (GRU) sequence model.

**Input:** chronological XSiteTraj event sequences with eight continuous
features per event.

**Rationale:**

-   Temporal information is sequential; aggregate features discard event
    order and local transitions.
-   A recurrent model can learn dependencies across ordered events and
    variable-length histories.
-   GRU provides gated recurrent sequence modelling with a simpler
    structure than a full LSTM.
-   It is a reasonable sequence-learning candidate for the available
    event-level data.

**Research support:**

-   Cho et al. (2014), *Learning Phrase Representations using RNN
    Encoder--Decoder for Statistical Machine Translation*, introduces
    the GRU-based recurrent encoder--decoder framework and demonstrates
    sequence representation learning.

**Implementation notes:** this paper supports the GRU architecture
generally; it is not a direct evaluation of this exact XSiteTraj privacy
attack. Use training-only normalization, padding/masking or packed
sequences, and avoid mixing identities across splits. The final pairwise
identity-comparison objective and label construction must be defined
before training.

### 6.4 Behavioural attacker --- HMM

**Selected model:** Hidden Markov Model.

**Input:** discretized XSiteTraj spatiotemporal observations (64
possible observation symbols in the current representation).

**Rationale:**

-   User behaviour can be represented as transitions among latent
    behavioural states.
-   An HMM explicitly models transition probabilities and observation
    likelihoods.
-   It offers a probabilistic and comparatively interpretable
    alternative to a neural sequence model.
-   It is suitable for testing whether recurring mobility patterns act
    as a behavioural fingerprint.

**Research support:**

-   Eshun and Palmieri (2024), *De-anonymisation of real-world location
    traces: two attacks based on the hidden Markov model*, directly
    applies HMMs to spatiotemporal mobility profiles for
    de-anonymisation. The paper uses spatial areas of interest as hidden
    states and temporal observations to build user mobility profiles.

**Implementation notes:** the current 64-symbol representation is an
observation alphabet, not the number of hidden states. The hidden-state
count, emission/transition estimation, smoothing, and comparison method
must be selected and validated. The paper's DBSCAN/AoI construction is a
useful reference, but AMIPO's current discretization is not identical to
that paper's method.

### 6.5 Cross-platform attacker --- Siamese neural network

**Selected model:** Siamese neural network.

**Input:** XSiteTraj cross-platform identity-pair features and labels.

**Rationale:**

-   Cross-platform linkage is fundamentally a comparison/matching task.
-   A Siamese architecture learns representations for two inputs using
    shared weights and compares them in a common embedding space.
-   It is naturally aligned with pairwise identity verification and
    similarity learning.
-   The existing XSiteTraj pair table provides positive and negative
    identity pairs.

**Research support:**

-   Qiao et al. (published in IEEE TNNLS, 2020; online 2019), *Siamese
    Neural Networks for User Identity Linkage Through Web Browsing*,
    applies Siamese networks to identity linkage across heterogeneous
    online services.

**Implementation notes:** define the two branches and shared encoder
clearly. Ensure pair construction respects identity-disjoint splits. The
strong negative-class imbalance (approximately 80% negative) must be
addressed in training and evaluation. Report ranking metrics in addition
to binary metrics where the attacker performs candidate ranking.

### 6.6 Multimodal attacker --- multi-branch MLP with late fusion

**Selected model:** multi-branch MLP with late fusion.

**Input:** modality-specific XSiteTraj features, identity links, and
modality masks; synthetic multimodal data remains available for pipeline
tests.

**Rationale:**

-   Modalities have different semantics and feature distributions.
-   Separate branches preserve modality-specific processing instead of
    flattening every signal into one undifferentiated vector.
-   Late fusion combines branch-level representations or predictions
    after modality-specific processing.
-   Modality masks can indicate which information is present and help
    the model handle incomplete modalities.
-   The architecture is modular: individual branches can be ablated or
    replaced.

**Research support:**

-   Zhao, Zhang, and Geng (2024), *Deep Multimodal Data Fusion*, surveys
    multimodal fusion architectures and discusses early, intermediate,
    late, and hybrid fusion strategies.
-   The broader multimodal deep-learning literature explains why
    separate modality processing and decision/representation fusion can
    be useful for heterogeneous inputs.

**Implementation notes:** the exact branch-to-modality mapping, fusion
point, loss, and missing-modality handling remain implementation
decisions. Avoid claiming that late fusion is universally superior;
compare it with simple concatenation or unimodal baselines if the
available data support a fair comparison.

------------------------------------------------------------------------

## 7. Attacker evaluation metrics

The accepted ILI design uses task-specific attacker metrics rather than
forcing every attacker into one metric.

  Attacker         Primary task metric
  ---------------- ---------------------
  Stylometric      Macro-F1
  Metadata         Macro-F1
  Temporal         Macro-F1
  Behavioural      Macro-F1
  Cross-platform   Precision@1 and MAP
  Multimodal       Macro-F1

Additional metrics should be reported where meaningful:

-   Precision, recall, and F1.
-   ROC-AUC and/or PR-AUC for binary classification.
-   Confusion matrix.
-   Calibration metrics if calibrated probabilities are used.
-   Precision@k / MAP for ranked identity linkage.
-   Per-split class counts and confidence intervals.

Accuracy alone is insufficient, particularly for imbalanced datasets.

### 7.1 Baselines

The accepted baseline for ILI is a prior-only attacker evaluated on the
same evaluation population.

-   For macro-F1 tasks, use the empirical prior-only macro-F1 baseline.
-   For ranking/linkage tasks, use an appropriate prior-only ranking
    baseline on the same candidate population.
-   Baseline and attacker scores must be computed on identical
    evaluation populations.

------------------------------------------------------------------------

## 8. Identity Leakage Index (ILI) v2.0

The accepted ILI design is baseline-adjusted and task-aware.

For attacker (i), define:

\[ R_i =
`\max`{=tex}`\left`{=tex}(0,`\frac{S_i-B_i}{1-B_i}`{=tex}`\right`{=tex})
\]

where:

-   (S_i) is the attacker's task-specific score.
-   (B_i) is the corresponding prior-only baseline score.
-   (R_i) is the attacker's baseline-adjusted leakage contribution.

The cumulative ILI is:

\[ ILI = 100`\left[
\alpha \max(R_1,\ldots,R_6)
+
(1-\alpha)\sum_{i=1}^{5}w_iR_i
\right]`{=tex}\]

Accepted parameters:

-   (`\alpha `{=tex}= 0.5).
-   (w_i = 0.2) for the five specialized attackers.
-   (`\sum`{=tex}\_{i=1}\^{5} w_i = 1).
-   The maximum term includes all six attackers.
-   The specialized-average term includes the first five attackers and
    excludes the multimodal attacker to avoid double-counting multimodal
    performance.

This construction combines a worst-case attacker component with an
average of specialized attacker capabilities.

**Important implementation requirement:** scores from different tasks
must be normalized against their own baselines before aggregation. The
raw macro-F1, Precision@1, and MAP values must not be averaged directly.

**Reporting:** always publish the six individual attacker scores, their
baselines, the six (R_i) values, the maximum component, the
specialized-average component, and the final ILI. A single aggregate ILI
without its components is not sufficiently interpretable.

------------------------------------------------------------------------

## 9. Protector and privacy--utility evaluation

### 9.1 Protector architecture

Each protector will be implemented independently, with its own
configuration and transformation method. Text and non-text
transformations may require separate interfaces.

A protector experiment should record:

-   Protector name and version.
-   Configuration and random seed.
-   Input dataset and split.
-   Output artifact.
-   Which modalities/features were changed.
-   Any information removed, generalized, perturbed, or retained.

### 9.2 Evaluation procedure

For each protector:

1.  Run the unprotected baseline through all attackers.
2.  Apply the protector to the relevant input.
3.  Run the same attackers against the protected output.
4.  Calculate task-specific metrics and ILI again.
5.  Measure retained utility using the downstream task's relevant
    metric.
6.  Compare privacy improvement against utility loss.

### 9.3 Required comparisons

At minimum, report:

-   Unprotected attacker performance.
-   Protected attacker performance.
-   Unprotected ILI.
-   Protected ILI.
-   Absolute and relative ILI reduction.
-   Utility before protection.
-   Utility after protection.
-   Utility degradation.
-   Per-attacker changes, not only aggregate changes.

The exact utility metrics and protector inventory are not finalized in
the current design and must be specified when those components are
implemented.

------------------------------------------------------------------------

## 10. Current implementation status

### Completed or prepared

-   Original synthetic-data pipeline and Phase-1 validation.
-   Initial attacker/protector project concept and adaptive attacker
    prototype.
-   Real-data mining and feature preparation for PAN20, Discord,
    XSiteTraj, and GitHub--Mastodon metadata.
-   Dataset registry and unified pair-dataset loader foundation.
-   Dataset audit and validation work described in this document.
-   Source data copied into `Version-2/data/source/RealWorldData/`.
-   Model-ready dataset copies placed under modality-specific `data/`
    directories.
-   XSiteTraj GRU and HMM sequence artifacts generated:
    -   `data/sequences/xsitetraj_gru.parquet`
    -   `data/sequences/xsitetraj_hmm.parquet`

### Next development work

1.  Finalize temporal and behavioural attacker input/label construction.
2.  Implement the six attacker classes.
3.  Implement the central attacker evaluator and ILI v2.0.
4.  Implement protector classes.
5.  Implement safety/utility evaluation.
6.  Implement experiment orchestration, tests, and final reproducibility
    packaging.

### Not yet claimed as complete

-   No final attacker performance results exist for the six selected
    real-data models.
-   The model choices are research-supported design decisions, not
    proven winners on AMIPO datasets.
-   Temporal/behavioural sequence representations exist, but their final
    identity-comparison training protocol remains to be implemented.
-   The exact HMM hidden-state count and state-estimation method are not
    finalized.
-   The exact multimodal branch structure and fusion objective are not
    finalized.
-   The complete protector list and utility metric suite are not
    finalized.
-   The adaptive planner's final policy is not finalized.
-   Dataset redistribution permissions have not been fully documented;
    verify them before publishing or sharing a complete project archive.

------------------------------------------------------------------------

## 11. Reproducibility and project conventions

-   Work from the `Version-2/` project root.

-   Activate the project environment using the project's Fish activation
    script:

    ``` fish
    source amipo/bin/activate.fish
    ```

-   Preserve the original source tree.

-   Do not overwrite source records during feature generation or
    protection experiments.

-   Keep generated features, sequences, models, logs, metrics, and plots
    in their designated directories.

-   Store configurations and random seeds with each experiment.

-   Fit all learned preprocessing on training data only.

-   Keep validation for model selection and test for final evaluation.

-   Exclude environment directories, caches, and temporary files from a
    release archive.

-   Include the scripts, schemas, manifests, source provenance, and
    dependency information required to reproduce preprocessing.

-   Before distributing the full project, verify the licences and
    redistribution conditions of every third-party dataset.

------------------------------------------------------------------------

## 12. Research references

The references below support the selected model families and evaluation
design. They are methodological support, not proof that the chosen AMIPO
model configurations are optimal.

1.  **Joachims, T. (1998).** "Text Categorization with Support Vector
    Machines: Learning with Many Relevant Features." *European
    Conference on Machine Learning*, pp. 137--142. DOI:
    [10.1007/BFB0026683](https://doi.org/10.1007/BFB0026683).\
    Relevance: support for linear SVMs in high-dimensional text
    classification.

2.  **Tyo, J., Dhingra, B., & Lipton, Z. C. (2023).** "VALLA:
    Standardizing and Benchmarking Authorship Attribution and
    Verification Through Empirical Evaluation and Comparative Analysis."
    *IJCNLP-AACL 2023*, pp. 649--660. DOI:
    [10.18653/v1/2023.ijcnlp-main.43](https://doi.org/10.18653/v1/2023.ijcnlp-main.43).\
    Relevance: authorship verification/attribution methodology,
    benchmark consistency, split design, and evidence that traditional
    n-gram methods remain competitive.

3.  **Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., &
    Gulin, A. (2018).** "CatBoost: Unbiased Boosting with Categorical
    Features." *Advances in Neural Information Processing Systems 31*.
    [Paper](https://arxiv.org/abs/1706.09516).\
    Relevance: CatBoost's ordered boosting and categorical-feature
    processing.

4.  **Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D.,
    Bougares, F., Schwenk, H., & Bengio, Y. (2014).** "Learning Phrase
    Representations using RNN Encoder--Decoder for Statistical Machine
    Translation." *EMNLP 2014*, pp. 1724--1734. DOI:
    [10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179).\
    Relevance: GRU-based recurrent sequence representation learning.

5.  **Eshun, S. N., & Palmieri, P. (2024).** "De-anonymisation of
    real-world location traces: two attacks based on the hidden Markov
    model." *Journal of Location Based Services*, 18(3), 272--301. DOI:
    [10.1080/17489725.2024.2385312](https://doi.org/10.1080/17489725.2024.2385312).\
    Relevance: direct use of HMM mobility profiles for location-trace
    de-anonymisation.

6.  **Qiao, Y., Wu, Y., Duo, F., Lin, W., & Yang, J. (2020).** "Siamese
    Neural Networks for User Identity Linkage Through Web Browsing."
    *IEEE Transactions on Neural Networks and Learning Systems*, 31(8),
    2741--2751. DOI:
    [10.1109/TNNLS.2019.2929575](https://doi.org/10.1109/TNNLS.2019.2929575).\
    Relevance: Siamese neural networks for user identity linkage across
    heterogeneous online services.

7.  **Zhao, F., Zhang, C., & Geng, B. (2024).** "Deep Multimodal Data
    Fusion." *ACM Computing Surveys*, 56(9), Article 216. DOI:
    [10.1145/3649447](https://doi.org/10.1145/3649447).\
    Relevance: taxonomy and design considerations for early,
    intermediate, late, and hybrid multimodal fusion.

### Reference qualification

A previous planning discussion mentioned "Kayed (2024)" in connection
with model research, but a complete bibliographic record could not be
verified from the available project context. It is therefore not used as
a supporting citation here. Add it only after its exact title, authors,
venue, and DOI/URL have been checked.

------------------------------------------------------------------------

## 13. Final project position

AMIPO has moved from a synthetic proof-of-concept to a real-data,
multi-attacker privacy evaluation framework. The real datasets have been
prepared for stylometric, metadata, cross-platform, temporal,
behavioural, and multimodal work. The major architectural decision is to
keep shared preparation centralized, attackers and protectors modular,
and evaluation centralized.

The immediate next step is attacker implementation---not another round
of broad dataset audits. Reopen a data-quality issue only when a
concrete implementation or evaluation result demonstrates that it
matters.
