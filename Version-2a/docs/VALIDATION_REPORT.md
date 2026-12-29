# Validation report

Generated during preparation of this source overlay.

## Passed

- Python compilation: `compileall` passed for the extracted project tree after the final patches.
- AST parse: all 147 Python source files in the supplied archive parsed without syntax errors.
- All 12 requested Python targets and the additional `run_fasp_v3.py` support file compile successfully.
- `config/amipo_pipeline.json`: parsed as valid JSON.
- `config/research_protectors.yaml`: parsed as valid YAML.
- Import checks passed for the modified Phase 8 attacker, metadata evaluator, ILI calculator, report finalizer, orchestrator, attacker-config selector, and research-protector runner.
- Synthetic strict-alignment test: reordered rows align by stable keys; mismatched key sets are rejected.
- Synthetic Phase 8 pair-construction test: train/validation/test pairs are generated deterministically and carry stable pair identity fields.
- Pipeline dependency ordering test: enabled safe stages resolve in dependency order.
- Configuration safeguard test: protector stages, attacker-training stages, and full ILI are disabled/gated by default.
- All four dataset schemas declare unique feature allowlists: PAN20 620, Discord 680, XSiteTraj pair-prefixed 102, LINKSOCIAL 38.

## Not run / limitations

- No real AMIPO dataset, trained model, Phase 4/8 result, or Phase 7 protector artifact was executed or modified.
- `pyarrow` is not installed in the validation environment, so `data/unified_loader.py` could not be imported or exercised against real Parquet files.
- The ZIP intentionally excludes raw datasets, Parquet/CSV result artifacts, trained models, and CELink source data. Real schema and identity-disjoint validation must be run in the user's project environment.
- Full ILI is intentionally disabled until the existing Phase 8 prediction artifacts are checked for `pair_id`/`split` provenance and Phase 4 `alpha_sweep` contains exactly one row for the requested alpha.
- Compile/import checks do not establish that all local data paths, external dependencies, model artifacts, or data schemas are valid.

## Important

This is a corrected source overlay, not a claim that `run_amipo.py --mode full` has been executed successfully. The next step is to install this overlay, run the first checks above, and inspect the dry-run and local artifact provenance before enabling any gated stage.
