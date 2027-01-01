# Baseline 4 — Pensa Pattern-Preserving Sequence k-Anonymization Adaptation

## Source and adaptation status
**Source:** “Pattern-Preserving k-Anonymization of Sequences and its Application to Mobility Data Mining” (2008).  
**AMIPO classification:** matched adaptation, not direct reproduction.

The adaptation quantizes each 8D XSiteTraj event feature vector into a discrete symbol using 32 k-means clusters. Rare patterns are detected and affected events are replaced with a frequent training centroid. This differs from the source paper's original sequence representation and does not establish global sequence k-anonymity.

## Implemented mechanism
The implementation quantizes event feature vectors using training-derived centroids (32 symbols), enumerates contiguous sequence patterns (the configured minimum/maximum pattern lengths are 2 and 4), counts support by distinct identity, and replaces events associated with rare patterns with a frequent training centroid. The output schema and sequence positions are preserved.

## Data and mechanism
- Input: `data/sequences/xsitetraj_gru.parquet`.
- Trajectories: 26,913; training trajectories: 18,849.
- k distinct identities: 5.
- Symbol clusters: 32.
- Patterns checked: 84,466.
- Rare patterns: 63,439.
- Rare-pattern hits: 131,109.
- Events suppressed/replaced: 249,359 of 2,012,556 (12.3901645%).
- Output: `results/evaluation/published_baselines/behavioural_pensa_sequence_kanon/xsitetraj_pensa_protected.parquet`.

## Temporal attacker results
The same recorded temporal GRU protocol was run on original and Pensa sequences for 12 epochs.

| Metric | Original test | Pensa test |
|---|---:|---:|
| Accuracy | 0.8421 | 0.8421 |
| Precision | 0.8186 | 0.8176 |
| Recall | 0.8791 | 0.8807 |
| F1 | 0.8477 | 0.8480 |
| ROC-AUC | 0.9132 | 0.9126 |

Validation: original accuracy 0.8325, precision 0.8085, recall 0.8713, F1 0.8387, ROC-AUC 0.9084; Pensa accuracy 0.8473, precision 0.8254, recall 0.8809, F1 0.8522, ROC-AUC 0.9124.

The test metrics are effectively unchanged. The adaptation does not demonstrate meaningful privacy reduction under the tested temporal GRU attacker.

## Corrected utility diagnostics and event-count caveat
- Matched sequences: 26,913.
- Sequence-length mismatches: 0.
- Event count in both original and output tables: 2,012,556.
- Aligned-event MAE: 0.954216.
- Aligned-event RMSE: 8.58652.
- Changed-event fraction: 0.123902.
- Per-dimension Wasserstein: [1.150816, 5.51084, 0.080878, 0.067585, 0.080009, 0.077503, 0.322045, 0.344051].
- Trajectory-mean feature MAE: 0.571131.
- Trajectory-mean feature RMSE: 3.105747.

The output preserves sequence positions and lengths. “Suppressed” events are represented by replacements with frequent centroids, not removed rows. This explains why the report records 249,359 events suppressed while the output still contains 2,012,556 event positions. The changed-event fraction closely matches the recorded suppression fraction.

Raw MAE/RMSE and Wasserstein values are scale-sensitive. They must not be interpreted as normalized utility loss, nor compared directly across feature dimensions. The first attempted utility commands incorrectly assumed 10 features; corrected inspection established 8D vectors. Only corrected 8D metrics above should be used.

## Limitations
- K-means symbols are derived from XSiteTraj 8D features; the source paper uses a different sequence representation.
- Replacement with a frequent centroid does not guarantee global sequence k-anonymity.
- Event count is preserved even though a subset of event representations is replaced.
- Temporal GRU results show negligible privacy improvement.

## Paper-use recommendation
Present Pensa as a sequence-pattern adaptation with a measurable 12.39% event-replacement rate and essentially unchanged temporal attacker performance. State clearly that sequence lengths are preserved and that the method does not provide a formal global k-anonymity guarantee.
