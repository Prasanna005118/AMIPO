# AMIPO Version-2a — Phase 4–9 Pipeline Report

- Run ID: `20261229_004751_276469`
- Mode: `safe`
- Status: **success**
- Started: 2026-12-29T00:47:51.276547+05:30
- Finished: 2026-12-29T00:47:51.278770+05:30

## Stage execution

| Phase | Stage | Status | Duration (s) |
|---:|---|---|---:|
| 4 | `phase4_existing_attackers` | `verified` |  |

## Existing artifact inventory

### Phase 4: Attacker suite — existing baseline artifacts — 7/7 present
- [x] `results/models/stylometric_discord.joblib`
- [x] `results/models/stylometric_pan20.joblib`
- [x] `results/models/metadata_catboost.joblib`
- [x] `results/models/temporal_gru.pt`
- [x] `results/models/behavioural_hmm_enriched.joblib`
- [x] `results/models/linksocial/linksocial_catboost.cbm`
- [x] `results/models/multimodal_mlp.pt`
### Phase 5: Centralized ILI — source artifacts requiring compatibility audit — 2/2 present
- [x] `results/evaluation/phase4/attacker_evaluation.json`
- [x] `results/evaluation/phase8/ili_full/ili_scenario_comparison.csv`
### Phase 6: Protector suite — existing protected artifacts — 6/6 present
- [x] `results/protectors/research/fasp_v2_2_lexpanded_ppdb/linksocial_profiles_protected.parquet`
- [x] `results/protectors/research/metadata_fa_ldp/fa_ldp_eps_0.5/metadata_v2_protected.csv`
- [x] `results/protectors/research/temporal/xsitetraj_gru_stochastic_shift_protected.parquet`
- [x] `results/protectors/research/behavioral/xsitetraj_gru_behavioral_protected.parquet`
- [x] `results/protectors/research/cross_platform/linksocial_pair_features_ic_protected.parquet`
- [x] `results/protectors/research/multimodal/xsitetraj_multimodal_representations_protected.parquet`
### Phase 7: Privacy and utility evaluation — 2/2 present
- [x] `results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv`
- [x] `results/evaluation/temporal_stochastic_shift_gru/seed_99/comparison.json`
### Phase 8: Experiment orchestration — 2/2 present
- [x] `config/amipo_pipeline.json`
- [x] `scripts/run_amipo.py`
### Phase 9: Completion and reproducibility — 1/2 present
- [ ] `README.md`
- [x] `data/dataset_manifest.json`

## Interpretation

Artifact presence is an inventory result, not proof that an experiment is methodologically valid.
Review input hashes, split/pair provenance, model configuration, and evaluation compatibility before claiming completion.
