# Baseline 3 — Local Preferential Anonymity (LPA) Temporal Adaptation

## Source and adaptation status
**Source:** “Privacy-Preserving Method for Trajectory Data Publication Based on Local Preferential Anonymity,” *Information* 14(3), 157 (2023), DOI `10.3390/info14030157`.  
**AMIPO classification:** partial-mechanism adaptation, not direct reproduction.

The AMIPO version performs local spatial-cell suppression/generalization. It does not reproduce the complete TP-tree, trajectory splitting or dummy-trajectory generation mechanism described by the source.

## Implemented mechanism
The method learns spatial-cell support from the training split only. A cell is treated as sufficiently supported when it contains at least five distinct training identities. Events in insufficiently supported cells are generalized to a nearest training-supported cell. The implementation's parameters are `--grid-degrees 0.01` and `--k 5`.

## Data and mechanism
- Input: `data/sequences/xsitetraj_gru.parquet`.
- Trajectories: 26,913; training trajectories: 18,849.
- k: 5 distinct training identities per spatial cell.
- Grid: 0.01 degrees.
- Training cells: 64,661; frequent cells: 10,679.
- Events: 2,012,556.
- Events generalized: 217,008 (10.782706%).
- Output: `results/evaluation/published_baselines/temporal_lpa_adaptation/xsitetraj_lpa_protected.parquet`.

The report records examples of source-cell to target-cell substitutions. The operation changes spatial coordinates and derived spatial/log-distance feature components; it is not simply timestamp noise.

## Temporal attacker results
The same recorded temporal GRU evaluation protocol was run on original and LPA sequences for 12 epochs.

| Metric | Original test | LPA test |
|---|---:|---:|
| Accuracy | 0.8421 | 0.8494 |
| Precision | 0.8186 | 0.8234 |
| Recall | 0.8791 | 0.8896 |
| F1 | 0.8477 | 0.8552 |
| ROC-AUC | 0.9132 | 0.9160 |

Validation: original accuracy 0.8325, precision 0.8085, recall 0.8713, F1 0.8387, ROC-AUC 0.9084; LPA accuracy 0.8362, precision 0.8150, recall 0.8698, F1 0.8415, ROC-AUC 0.9123.

The attacker's performance is slightly higher on LPA-protected data. This experiment does not demonstrate a privacy improvement under the tested temporal attacker.

## Corrected utility diagnostics
The final correct feature schema is a variable-length sequence of 8D event vectors. A prior diagnostic incorrectly assumed 10 dimensions; its output is superseded and must not be cited.

- Matched sequences: 26,913.
- Sequence-length mismatches: 0.
- Original/protected event count: 2,012,556 / 2,012,556.
- Event-count ratio: 100%.
- Aligned-event MAE: 0.010249.
- Aligned-event RMSE: 0.163861.
- Changed-event fraction: 0.204227.
- Per-dimension Wasserstein: [0.005231, 0.007626, 0, 0, 0, 0, 0, 0.022996].
- Trajectory-mean feature MAE: 0.008017.
- Trajectory-mean feature RMSE: 0.054754.

The 20.42% changed-event fraction means at least one feature changed for that share of aligned events; it is not the event-generalization fraction from the mechanism report (10.78%), because the diagnostics count any aligned feature difference. Event count and sequence lengths are preserved.

## Limitations
- Partial LPA mechanism, not complete paper reproduction.
- k is per training spatial cell, not trajectory-level k-anonymity.
- No formal anonymity guarantee is established.
- Utility diagnostics are feature-space measurements; downstream mobility-task utility was not separately established.
- The attacker result is negative: LPA did not lower temporal GRU performance.

## Paper-use recommendation
Report LPA as a partial published-method adaptation with explicit mechanism coverage. Present the temporal GRU result as a negative result and the feature-space distortion diagnostics separately. Do not claim LPA protects trajectories merely because 10.78% of events were generalized.
