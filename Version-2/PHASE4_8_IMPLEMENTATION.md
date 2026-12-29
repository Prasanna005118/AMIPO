# AMIPO Version 2 — Phases 4–8 implementation notes

## Phase 4: central attacker evaluation

Implemented:
- Task-aware classification and ranking evaluation.
- Prior-only macro-F1 baseline for classification.
- Expected random-AP baseline for ranking.
- Baseline-adjusted normalized leakage.
- Family-level aggregation with explicit `min`, `mean`, or `max` dataset aggregation.
- Configurable alpha sweep from 0 to 1.
- Row-bootstrap confidence intervals for classification and eligible-query bootstrap intervals for ranking.
- Explicit reporting of ranking coverage and no-positive queries.
- A JSON manifest that marks which model/dataset outputs are primary.

Run from the Version-2 root:

```fish
python -m evaluation.attacker_evaluator
```

Sensitivity experiments:

```fish
python -m experiments.runner --alphas 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 --aggregation min
python -m experiments.runner --alphas 0,0.25,0.5,0.75,1 --aggregation mean
python -m experiments.runner --alphas 0,0.25,0.5,0.75,1 --aggregation max
```

Manifest:
`experiments/configs/attacker_evaluation.json`

Outputs:
- `results/evaluation/phase4/attacker_evaluation.json`
- `results/evaluation/phase4/attacker_evaluation.csv`
- `results/evaluation/phase4/ili_alpha_sensitivity.csv`

Only test artifacts belong in the final reported ILI. Configuration/model selection must use validation data and be frozen before final test evaluation.

### Important interpretation constraints

- The behavioural HMM classification entry is marked provisional. It is not equivalent to the intended behavioural retrieval task.
- XSiteTraj Siamese MAP is conditional on eligible queries. Coverage and no-positive query count are reported; coverage is not silently treated as 100%.
- LINKSOCIAL has three candidates per query. Its MAP must not be described as unrestricted large-gallery retrieval.
- The default minimum aggregation across datasets is a conservative sensitivity choice, not a proven universal estimator. Report min/mean/max sensitivity.
- Confidence intervals are per-artifact normalized leakage intervals. The current ILI alpha-sweep output does not claim a fully joint confidence interval for the complete ILI; a hierarchical bootstrap across datasets/families is a separate statistical validation step.

## Phase 5: protector framework

Implemented a common `Protector` interface and three numeric feature transformations:
- Gaussian noise (`sigma`)
- Feature dropout (`drop_fraction`)
- Quantile feature quantization (`bins`)

These are baseline transformation mechanisms for experimentation, not claims that they are the optimal or final AMIPO protector set. They operate on numeric feature columns and preserve non-feature columns.

Example:

```fish
python -m evaluation.safety_utility --input data/metadata/metadata_v2.csv --output results/protected/metadata_noise.csv --protector gaussian_noise --params '{"sigma":0.05,"seed":42}'
```

## Phase 6: safety and utility

The current evaluator applies a protector and records feature distortion (normalized RMSE and correlation). This is a feature-preservation diagnostic, not downstream task utility and not a privacy score.

A protected artifact must be evaluated by the matching attacker using the same split definitions, training protocol and validation-only model selection before making claims about leakage reduction. Existing attacker classes currently load fixed dataset paths internally; protected-input adapters are therefore still required before the full attacker suite can be transparently rerun on every transformed artifact.

## Phase 7: experiment orchestration

Implemented Phase-4 sensitivity runner and immutable run settings record. The runner captures alpha values, dataset aggregation and manifest used. Extend the same manifest-driven pattern for protector parameters only after protected-input adapters are connected; do not compare a newly trained protected-data attacker against a baseline trained under a different protocol without documenting that choice.

## Phase 8: tests and reproducibility

Run:

```fish
pytest -q
```

The current tests cover ILI normalization, alpha endpoints, monotonicity and invalid alpha handling. Full integration tests require the original datasets and generated prediction artifacts, which are intentionally not included in the source-only archive.

## Data/artifact requirements

The uploaded source archive did not include `data/` or `results/`. The manifest therefore uses the known artifact layout from the project history, but the paths must be checked against the actual local result files. Missing artifacts are reported explicitly; the evaluator refuses to invent a complete ILI when no valid primary family set is available.
