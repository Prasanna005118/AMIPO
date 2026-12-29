# AMIPO Phase 6 — evaluation harness

This package adds a conservative Phase 6 evaluation layer. It does **not** modify protector implementations, existing attacker results, Phase 4 ILI, or the research-protector outputs.

## Important distinction

There are two stages:

1. `phase6_audit.py`: checks artifact alignment, row counts, split consistency where configured, and descriptive distortion. This is an integrity/utility audit, **not** an attacker evaluation.
2. `phase6_score.py`: consumes baseline and protected **test prediction artifacts** produced by separately trained attackers. It reuses `evaluation.attacker_evaluator` and `evaluation.ili` from your project and calculates a separate protected ILI.

The scoring harness deliberately does not invent attacker adapters. The six protector outputs have different data contracts; in particular, text, metadata, GRU sequences, XSiteTraj pairs, and multimodal user rows cannot safely be evaluated through one generic classifier.

## Install

Copy `evaluation/phase6_audit.py`, `evaluation/phase6_score.py`, and the two example JSON files into the project. Keep your existing `evaluation/ili.py` and `evaluation/attacker_evaluator.py`.

Dependencies are the same as the existing project evaluation (`numpy`, `pandas`, `scikit-learn`, plus `pyarrow` for parquet).

## Run artifact audit

Copy `config/phase6_artifacts.example.json` to `config/phase6_artifacts.json`, then verify each source/protected path and alignment key against the actual Version-2a dataset. Do not use guessed keys. For sequence data, the alignment key must uniquely identify each row; add `split` to keys if needed.

Fish:
```fish
cp config/phase6_artifacts.example.json config/phase6_artifacts.json
python evaluation/phase6_audit.py --config config/phase6_artifacts.json
```

The example's metadata `pair_id` and identity/platform keys are placeholders to verify against the actual schemas. The audit will fail closed on missing/duplicate keys or split mismatch. For representation outputs, populate `numeric_columns` with the exact comparable original/protected columns; empty lists intentionally avoid comparing semantically different feature spaces.

## Prediction contract

Copy `config/phase6_predictions.example.json` to `config/phase6_predictions.json`. For every evaluation, supply:
- baseline test predictions from an attacker trained on original training data;
- protected test predictions from the same attacker family/architecture trained on protected training data;
- identical held-out identities/rows and labels;
- for ranking, identical query identities, candidate pools, candidate counts, labels, and query coverage.

Classification prediction files require `y_true`, `y_pred`. Ranking files require configured query columns, `label`, and `score`. Ranking is evaluated using the existing MAP implementation and chance baseline. Preserve LINKSOCIAL's original three-candidate/one-positive retrieval protocol.

Do not train or tune on test data. Use validation for threshold/model selection, then export test predictions once. A baseline-trained attacker evaluated on protected test inputs is a useful *transfer attack*, but it is a different experiment and must be reported separately.

Fish:
```fish
python evaluation/phase6_score.py --manifest config/phase6_predictions.json
```

## Protector-specific evaluation contracts to implement

| Protector | Privacy attacker(s) | Utility / validity checks |
|---|---|---|
| Stylometric text | Stylometric attacker retrained on protected bios | Text length/content retention; original split and identity membership |
| Metadata | Metadata attacker retrained on protected feature pairs | Numeric bounds, categorical domain, missingness, downstream metadata task |
| Temporal | GRU and temporal-fingerprint attacker(s) | Event count, interval distortion, order, duration, coverage |
| Behavioural | HMM and temporal-fingerprint attacker(s) | Sequence lengths/shapes, finite values, per-dimension distribution and task utility |
| Cross-platform | XSiteTraj Siamese attacker; keep LINKSOCIAL separate | Pair labels, endpoint identities/platforms, MAP/P@1 and binary metrics |
| Multimodal | Multimodal attacker and modality-specific probes | Keyed modality masks, availability, feature integrity, task utility |

## Important methodological constraints

- The original and protected attacker must use the same split definitions. Train each independently on its respective training partition; use validation only for model/threshold selection.
- Keep identity-disjoint partitions where the original dataset defines them.
- Never overwrite `results/attackers/` or the Phase 4 outputs. Write Phase 6 outputs under `results/evaluation/phase6/`.
- Do not collapse multiple attackers in one family into multiple ILI votes. Mark exactly one primary test evaluation per family/dataset stratum; use alternatives as sensitivity/diagnostic entries.
- Report ranking coverage with MAP. MAP conditional on eligible queries is not comparable if coverage changes.
- Compare normalized leakage only when baseline metric and chance baseline are identical and the task population is identical.
- Existing `evaluation/ili.py` defaults to `min` dataset aggregation and excludes `multimodal` from specialized families. Preserve this unless a documented methodology decision changes it.
- Metadata protector currently specifies epsilon per field. The overall budget composes across released fields; do not claim a total epsilon of 1 without a composition allocation and fixed public categorical domains.
- The adversarial representation protectors' platform-prediction head is not sufficient evidence of downstream identity-matching utility. Add a task-aligned utility evaluation before claiming utility preservation.
- The multimodal runner's `metadata_available` activity mask must be checked against the mask schema before interpreting the activity modality results.
- The behavioural transform preserves per-dimension moments by design; those moments may remain identifying. Evaluate them with the relevant attackers.
- Cross-platform endpoint matching must remain keyed by `(identity, platform)`, never identity alone.

## What this package intentionally does not do

It does not automatically rerun the six attackers. The project contains distinct attacker APIs and dataset representations; silently guessing how to adapt them would risk invalid results. Once the exact local schemas and per-attacker train/predict interfaces are confirmed, adapters can be added one family at a time.
