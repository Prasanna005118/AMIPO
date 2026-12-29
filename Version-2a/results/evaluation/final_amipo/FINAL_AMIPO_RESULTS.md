# AMIPO Version-2a — Consolidated Numerical Results

- Generated (UTC): 2026-12-29T09:37:58.771221+00:00
- Source artifacts reused; no attackers trained, no protectors rerun, no ILI recomputed.
- ILI status: six-family composite with disclosed protocol mix; not protocol-homogeneous.

## Overall ILI

| Metadata ε | Baseline ILI | Protected ILI | Reduction (points) | Reduction (%) |
|---:|---:|---:|---:|---:|
| 0.5 | 67.4687 | 57.9791 | 9.4896 | 14.07% |
| 1 | 67.4687 | 60.8049 | 6.6638 | 9.88% |
| 2 | 67.4687 | 62.0919 | 5.3768 | 7.97% |

## Per-family leakage

| ε | Family | Baseline | Protected | Reduction | Coverage |
|---:|---|---:|---:|---:|---|
| 0.5 | cross_platform | 0.744687 | 0.744687 | 0.000000 | updated_LINKSOCIAL_MAP_XSiteTraj_held_at_Phase4 |
| 0.5 | temporal | 0.013612 | 0.013577 | 0.000035 | included_using_paired_timestamp_fingerprint_proxy_not_phase4_GRU |
| 0.5 | stylometric | 0.588415 | 0.588415 | 0.000000 | included_no_improvement_assumed |
| 0.5 | metadata | 0.680026 | 0.056503 | 0.623522 | Phase4 baseline retained |
| 0.5 | behavioural | 0.734266 | 0.725164 | 0.009102 | updated_matched_adaptive_phase8 |
| 0.5 | multimodal | 0.722230 | 0.192952 | 0.529278 | updated_matched_adaptive_phase8 |
| 1 | cross_platform | 0.744687 | 0.744687 | 0.000000 | updated_LINKSOCIAL_MAP_XSiteTraj_held_at_Phase4 |
| 1 | temporal | 0.013612 | 0.013577 | 0.000035 | included_using_paired_timestamp_fingerprint_proxy_not_phase4_GRU |
| 1 | stylometric | 0.588415 | 0.588415 | 0.000000 | included_no_improvement_assumed |
| 1 | metadata | 0.680026 | 0.244893 | 0.435132 | Phase4 baseline retained |
| 1 | behavioural | 0.734266 | 0.725164 | 0.009102 | updated_matched_adaptive_phase8 |
| 1 | multimodal | 0.722230 | 0.192952 | 0.529278 | updated_matched_adaptive_phase8 |
| 2 | cross_platform | 0.744687 | 0.744687 | 0.000000 | updated_LINKSOCIAL_MAP_XSiteTraj_held_at_Phase4 |
| 2 | temporal | 0.013612 | 0.013577 | 0.000035 | included_using_paired_timestamp_fingerprint_proxy_not_phase4_GRU |
| 2 | stylometric | 0.588415 | 0.588415 | 0.000000 | included_no_improvement_assumed |
| 2 | metadata | 0.680026 | 0.330690 | 0.349336 | Phase4 baseline retained |
| 2 | behavioural | 0.734266 | 0.725164 | 0.009102 | updated_matched_adaptive_phase8 |
| 2 | multimodal | 0.722230 | 0.192952 | 0.529278 | updated_matched_adaptive_phase8 |

## Utility diagnostics (native units; not combined)

| Protector | Available numeric measurements |
|---|---|
| temporal_ar1 | mean_absolute_displacement_seconds=47.78384641049243; median_absolute_displacement_seconds=40.396658; p95_absolute_displacement_seconds=117.43570825 |
| behavioral_sequence | mean_absolute_change=0.654152114196814; p95_absolute_change=2.18510397903869; changed_value_fraction=1.0 |
| metadata_fa_ldp_seed_11_eps_0.5 |  |
| metadata_fa_ldp_seed_11_eps_1 |  |
| metadata_fa_ldp_seed_11_eps_2 |  |
| metadata_fa_ldp_seed_22_eps_0.5 |  |
| metadata_fa_ldp_seed_22_eps_1 |  |
| metadata_fa_ldp_seed_22_eps_2 |  |
| metadata_fa_ldp_seed_33_eps_0.5 |  |
| metadata_fa_ldp_seed_33_eps_1 |  |
| metadata_fa_ldp_seed_33_eps_2 |  |
| metadata_fa_ldp_seed_44_eps_0.5 |  |
| metadata_fa_ldp_seed_44_eps_1 |  |
| metadata_fa_ldp_seed_44_eps_2 |  |
| metadata_fa_ldp_seed_55_eps_0.5 |  |
| metadata_fa_ldp_seed_55_eps_1 |  |
| metadata_fa_ldp_seed_55_eps_2 |  |
| unrestricted_ic_pair_features |  |
| multimodal_encoder | finite_fraction=1.0; zero_fraction=0.0; dead_dimensions=0.0; embedding_dimensions=32.0; rows=27607.0 |

## Existing protector privacy evidence

See `protector_privacy_evidence.csv` for the existing per-experiment metrics.

## Protocol qualifications

- Stylometric: no compatible protected PAN20/Discord evaluation; baseline retained.
- Temporal: timestamp-fingerprint paired retrieval proxy, not the Phase 4 GRU task.
- Cross-platform: LINKSOCIAL MAP updated; XSiteTraj Phase 4 component retained.
- Behavioural and multimodal: matched adaptive Phase 8 predictions.
- Utility: heterogeneous diagnostics are preserved in native units; no unsupported global utility score is calculated.
- FA-LDP: reported epsilon is feature-level composition, not certified user-level DP.
- LINKSOCIAL: three candidates per query; ranking results are not open-world retrieval.

## Files generated

- `overall_ili_comparison.csv`
- `family_protection_comparison.csv`
- `utility_diagnostics.csv`
- `protector_privacy_evidence.csv` (when source exists)
- `final_amipo_results.json`
- `FINAL_AMIPO_RESULTS.md`
