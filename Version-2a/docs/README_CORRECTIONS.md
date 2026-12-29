# AMIPO Version-2a correction bundle

## Included changes

1. `config.yaml`: preserves existing `text_v2` settings and adds `paths.data_root: data` and `paths.results: results`.
2. `data/dataset_registry.py`: reads the configured data root, supports `AMIPO_DATA_ROOT`, validates configuration presence, and preserves all four dataset definitions.
3. `data/unified_loader.py`: validates schema JSON syntax and optional `required_columns`; enforces identity-disjoint splits for XSiteTraj and LINKSOCIAL when those datasets declare it. PAN20 is intentionally exempt because its existing loader contract retains cross-split pairs; Discord is not identity-disjoint.
4. `scripts/run_amipo.py`: fixes `--mode evaluate` so evaluation stages are actually selected; dry-run now lists enabled stages only.
5. `config/amipo_pipeline.json`: fixes research-protector config path, Phase 8 report outputs, and ILI output declarations. Adds a disabled attacker-suite stage rather than silently implying the full attacker suite is orchestrated.

## Important limitations

- This is a targeted correction bundle for defects confirmed from the supplied 46-file archive. It is not a claim that all 212 project Python files have been reviewed or corrected.
- `run_research_protectors.py` imports `protectors.research.adversarial_multiclass` and the IC engine, and delegates text processing to `scripts/run_fasp_v3.py`; those dependencies were not included in the archive. They must be present in the checkout.
- The schema validator only checks JSON syntax and `required_columns` when that key is provided. It does not invent a schema convention for older schema files.
- The identity-disjoint check requires `identity_a` and `identity_b` columns for XSiteTraj/LINKSOCIAL. If your current artifacts use different names, the loader will stop with an explicit error rather than silently skip the check.
- `requirements.txt` is intentionally not expanded: the supplied file only represents the previously pinned data-layer environment, not the full ML runtime. Installing speculative dependency pins could destabilize the working environment.
- No experiment outputs or existing results are modified by this bundle.
