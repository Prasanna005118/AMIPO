# AMIPO Version-2a corrected source overlay

This ZIP is a source/configuration overlay. It does not contain datasets, trained models, protector outputs, or evaluation results.

## Install safely

Run from the AMIPO Version-2a project root. First back up the files that will be replaced, then extract this ZIP into the project root.

```fish
set backup "backups/amipo_pre_repair_"(date +%Y%m%d_%H%M%S)
mkdir -p $backup
for f in scripts/run_phase8_evaluation.py scripts/run_phase8_attackers.py scripts/evaluate_metadata_fa_ldp.py scripts/calculate_full_ili.py scripts/finalize_phase8.py scripts/run_amipo.py config/amipo_pipeline.json scripts/run_research_protectors.py config/research_protectors.yaml scripts/run_attackers.py scripts/select_attacker_configs.py data/unified_loader.py data/dataset_registry.py scripts/run_fasp_v3.py data/cross_platform/xsitetraj_schema.json
    mkdir -p "$backup/(dirname $f)"
    cp -a "$f" "$backup/$f"
end
unzip -o AMIPO_corrected_source.zip -d .
```

The ZIP contains `REPAIR_MANIFEST.json` and `VALIDATION_REPORT.md`. Do not delete the backup until the replacement audit is complete.

## Safety defaults

- `research_protectors` and `identity_compartmentalization` are disabled in the pipeline manifest. Existing Phase 7 outputs are treated as immutable inputs.
- Phase 4 attacker training and Phase 8 adaptive attacker training are disabled.
- `scripts/run_research_protectors.py` runs no protectors by default. A protector must be enabled in `config/research_protectors.yaml` or selected explicitly with `--only`.
- Cross-platform IC has no implicit policy key. It refuses to run until `cross_platform.params.policy_key` is explicitly chosen.
- The full ILI stage is gated. The new adaptive prediction writer emits stable `pair_id` and `split` provenance, while older prediction files may not. The ILI stage must remain disabled until the current local artifacts pass the strict alignment audit and the configured alpha is confirmed in the Phase 4 `alpha_sweep`.

## First checks after installation

```fish
python -m compileall -q data scripts
python scripts/run_amipo.py --mode dry-run
```

The dry-run checks the local required files and dependencies. It may report blocked stages if local datasets or result artifacts are missing; this source ZIP intentionally excludes them. Do not use `--force` or enable protector/attacker-training stages during the source audit.
