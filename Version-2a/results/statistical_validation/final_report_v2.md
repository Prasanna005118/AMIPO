# AMIPO Gap 3 — Statistical validation

- Extracted metric rows: **1200**
- Paired effects computed: **192**
- Phase 8 comparison files found: **15/15**
- Balanced IC seed runs found: **5/5**

## Coverage and validation

Expected Phase 8 and Balanced IC seeds: 101, 202, 303, 404, 505.
Metadata seeds are separate: 11, 22, 33, 44, 55.

See `run_manifest_v2.json` for per-arm, per-metric seed coverage and missing-input warnings.

## Statistical methodology

Paired deltas are protected/policy minus baseline.
- Phase 8: protected versus original.
- Balanced IC: each policy versus Original_baseline.
- Metadata: each FA-LDP epsilon arm versus original_baseline.

Exact two-sided sign-flip permutation p-values are computed over paired seeds.
Holm correction is applied across all reported paired tests.

The metadata account-cluster bootstrap output is preserved separately in `metadata_account_cluster_bootstrap_preserved.csv`.
It is not replaced by seed-level inference.

## Interpretation limitations

**Important:** Phase 8 and Balanced IC repeats reuse the fixed data split.
Their intervals and tests quantify variation across training seeds, not independent user-level or population uncertainty.
Five seeds provide limited inferential power.

## Input issues

- None detected.
