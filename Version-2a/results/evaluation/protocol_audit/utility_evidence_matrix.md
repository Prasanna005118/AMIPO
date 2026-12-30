# AMIPO Utility Evidence Matrix

| Experiment | Status | Artifact | Exists |
|---|---|---|---|
| temporal_matp_v3_gru | evaluated | `results/evaluation/temporal_mobility_utility/next_location_utility.json` | YES |
| temporal_matp_v3_gru | evaluated | `results/evaluation/temporal_mobility_utility/next_location_utility.csv` | YES |
| metadata_fa_ldp | diagnostics_evaluated | `results/evaluation/metadata_feature_utility/metadata_feature_utility_per_seed.csv` | YES |
| metadata_fa_ldp | diagnostics_evaluated | `results/evaluation/metadata_feature_utility/metadata_feature_utility_summary.csv` | YES |
| behavioural_phase8 | diagnostics_evaluated | `results/evaluation/phase8/phase8_utility_summary.csv` | YES |
| behavioural_phase8 | diagnostics_evaluated | `results/evaluation/final_amipo_utility/utility_report.json` | YES |
| multimodal_phase8 | diagnostics_evaluated | `results/evaluation/final_amipo_utility/utility_report.json` | YES |
| multimodal_phase8 | diagnostics_evaluated | `results/evaluation/phase8/phase8_utility_summary.csv` | YES |
| linksocial_ic | evaluated | `results/protectors/identity_compartmentalization/ic_pareto_frontier.csv` | YES |
| linksocial_ic | evaluated | `results/protectors/identity_compartmentalization/sad_pareto_frontier.csv` | YES |
| linksocial_ic | evaluated | `results/protectors/identity_compartmentalization/combined_pareto_frontier.csv` | YES |
| stylometric_linksocial_bio_v2 | diagnostics_evaluated | `results/evaluation/phase8/phase8_utility_summary.csv` | YES |
| stylometric_linksocial_bio_v2 | diagnostics_evaluated | `results/evaluation/final_amipo_utility/utility_report.json` | YES |

## Limitations

### temporal_matp_v3_gru
- Newly defined utility task, not a pre-existing benchmark.
- Measures next-location prediction, not all possible trajectory utility.
- Results are conditional on this dataset and its existing split.
- Persistence baseline has lower mean error than the Ridge model.
- Models are independently fitted per arm; this is not a frozen-model evaluation.
### metadata_fa_ldp
- Feature-level distortion is not downstream task utility.
- Raw RMSE averages across differently scaled features are not directly interpretable as a global utility score.
### behavioural_phase8
- Feature perturbation and moment drift do not establish downstream task preservation.
### multimodal_phase8
- Embedding integrity does not establish downstream task preservation.
- Phase 6 pair classification measures cross-platform identity linkability, not legitimate task utility.
- The reduction in attacker performance is privacy evidence, not utility evidence.
### linksocial_ic
- Single-seed evidence; exploratory.
- Ranking evaluation uses candidate groups of three, not unrestricted gallery retrieval.
- Residual identity linkability remains after protection.
### stylometric_linksocial_bio_v2
- Transformation coverage does not establish semantic preservation.
- Existing semantic acceptance diagnostics do not establish downstream task utility.
