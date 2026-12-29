# AMIPO research protector integration

This patch adds one CLI runner for the six research protector experiments. It does
not overwrite source datasets, attacker models, baseline results, or V1 protectors.

## Files

- `scripts/run_research_protectors.py` — orchestrates all six integrations.
- `protectors/research/adversarial_multiclass.py` — corrected multiclass adversarial
  encoders for identity suppression.
- `config/research_protectors.yaml` — dataset paths and experiment settings.

Copy these files into the root of `~/Desktop/AMIPO/Version-2a`, preserving paths.

## Dependencies

Activate the Version-2a environment, then ensure these are installed:

```fish
python -m pip install numpy pandas pyarrow pyyaml torch
```

Your existing six protector implementation files must remain in
`protectors/research/`. This patch imports their current APIs.

## Run one protector at a time

```fish
python scripts/run_research_protectors.py --only text
python scripts/run_research_protectors.py --only metadata
python scripts/run_research_protectors.py --only temporal
python scripts/run_research_protectors.py --only behavioral
python scripts/run_research_protectors.py --only cross_platform
python scripts/run_research_protectors.py --only multimodal
```

Run all six:

```fish
python scripts/run_research_protectors.py
```

## Output

All outputs and `run_manifest.json` are written below:

`results/protectors/research/`

The runner writes new output files only. It never modifies the source Parquet/CSV
files or the existing attacker results.

## Experiment notes that matter

1. **Text:** uses the raw `bio` field in LINKSOCIAL profiles. It does not pretend
   that precomputed PAN20/Discord pair-feature vectors are raw text.
2. **Metadata:** the configured epsilon is per field. Privacy loss composes across
   released fields. Numeric bounds are starting values and must be checked against
   the metadata feature-generation definitions before claiming a formal guarantee.
   The current metadata protector's categorical domain is inferred from the
   observed table, so this experiment should be reported as an empirical
   randomized-response baseline, not a fully specified public-domain LDP release.
3. **Temporal:** perturbs the timestamp lists in `xsitetraj_gru.parquet` independently
   per user/platform sequence. It preserves the ordering constraint.
4. **Behavioural:** perturbs each sequence's 8-dimensional `features` array.
   Confirm the feature-dimension semantics and configure `dimension_bounds` before
   interpreting coordinate validity or utility. This mechanism is not DP.
5. **Cross-platform:** trains on user-level numeric features, with platform as the
   utility task and unified identity as a multiclass adversarial target. It then
   rebuilds pair features from protected endpoint representations. This is a new
   representation space, not the original 204-feature space; evaluate it with the
   cross-platform attacker retrained on the protected train split.
6. **Multimodal:** uses temporal, spatial, mobility, and activity numeric blocks.
   It uses the availability masks and does not invent text/interaction feature
   vectors. Platform is the utility task; unified identity is the multiclass
   adversarial target.

## Important evaluation protocol

Do not compare protected outputs against the old attacker results as if the model
were unchanged. For each protected representation:

- Fit preprocessing and attacker models on the protected **train** split.
- Select hyperparameters/thresholds on protected **validation** only.
- Report final metrics on protected **test** only.
- Keep the original split assignments and identity-disjoint constraints.
- Run the existing centralized evaluation/ILI stage against the new results.

The runner creates protected data; it does not itself retrain the six attacker
pipelines or calculate ILI. Those are separate evaluation steps.
