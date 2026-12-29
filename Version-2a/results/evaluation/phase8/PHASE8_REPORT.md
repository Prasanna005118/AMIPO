# AMIPO Phase 8 Evaluation

- Generated: 2026-12-29T13:10:19.763839+00:00
- Protectors were executed earlier in this full pipeline; this step only computes diagnostics.
- Baseline artifacts were not modified.

## Utility diagnostics

| Protector | Available measurements |
|---|---|
| temporal_ar1 | mean_absolute_displacement_seconds=47.78384641049243, p95_absolute_displacement_seconds=117.43570825 |
| behavioral_sequence | mean_absolute_change=0.654152114196814, changed_value_fraction=1.0 |
| metadata_fa_ldp_seed_11_eps_0.5 | See JSON/CSV |
| metadata_fa_ldp_seed_11_eps_1 | See JSON/CSV |
| metadata_fa_ldp_seed_11_eps_2 | See JSON/CSV |
| metadata_fa_ldp_seed_22_eps_0.5 | See JSON/CSV |
| metadata_fa_ldp_seed_22_eps_1 | See JSON/CSV |
| metadata_fa_ldp_seed_22_eps_2 | See JSON/CSV |
| metadata_fa_ldp_seed_33_eps_0.5 | See JSON/CSV |
| metadata_fa_ldp_seed_33_eps_1 | See JSON/CSV |
| metadata_fa_ldp_seed_33_eps_2 | See JSON/CSV |
| metadata_fa_ldp_seed_44_eps_0.5 | See JSON/CSV |
| metadata_fa_ldp_seed_44_eps_1 | See JSON/CSV |
| metadata_fa_ldp_seed_44_eps_2 | See JSON/CSV |
| metadata_fa_ldp_seed_55_eps_0.5 | See JSON/CSV |
| metadata_fa_ldp_seed_55_eps_1 | See JSON/CSV |
| metadata_fa_ldp_seed_55_eps_2 | See JSON/CSV |
| unrestricted_ic_pair_features | See JSON/CSV |
| multimodal_encoder | embedding_dimensions=32, dead_dimensions=0 |

## Privacy evaluation status

- **adaptive_attacker_suite:** loaded
- **metadata_fa_ldp_adaptive_five_seed:** loaded
- **temporal_ar1:** not_evaluated_by_gru_attacker
- **behavioral_sequence:** completed
- **unrestricted_ic:** completed
- **multimodal_encoder:** completed

## Limitations and required follow-up

- Metadata FA-LDP attacker comparison JSON was not found.
- This runner does not retrain or evaluate attackers; it prevents invalid privacy claims caused by incompatible input representations.
- Frozen and adaptive attacker results must be produced by matched attacker pipelines using identical train/validation/test identities and pair/query construction.
- A missing or failed adaptive result is reported as missing; no privacy benefit is inferred from utility-only diagnostics.
- FA-LDP epsilon values are feature-level composed values from the existing privacy-accounting artifacts; do not describe them as certified user-level differential privacy.
- The LINKSOCIAL ranking task has three candidates per query; report MAP/MRR/Precision@1 with query coverage, not as unrestricted large-gallery retrieval.
