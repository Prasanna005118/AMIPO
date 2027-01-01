# AMIPO — Three-Family Adaptive Evidence

- Source experiment: `20261229_165458`
- Full experiment status: `completed`
- This is a reporting/provenance integration; no protector or attacker was rerun.

## Executive finding

The three requested family experiments are already present and completed in the source run. The missing work is to expose them consistently in the consolidated results and dashboard. Their metrics must remain task-specific; do not merge them into one cross-family F1 chart.

## Stylometric — LINKSOCIAL biography-only

- Baseline test F1: **0.626461**
- Frozen attacker on protected biographies F1: **0.624634**
- Adaptive attacker on protected biographies F1: **0.615628**
- Adaptive F1 delta: **-0.010833**
- Baseline / protected ROC-AUC: 0.800666 / 0.799398
- FASP profiles changed: 3,333/23,187 (14.37%)

Interpretation: the matched adaptive result exists, but the measured reduction is small. Only the reported fraction of profiles had a changed biography. This is a LINKSOCIAL result, not a protected PAN20/Discord result.

## Metadata — FA-LDP

| Epsilon per feature | Baseline normalized leakage | Protected normalized leakage | Delta | Seeds improved |
|---:|---:|---:|---:|---:|
| 0.5 | 0.680026 | 0.056503 | -0.623522 | 5/5 |
| 1 | 0.680026 | 0.244893 | -0.435132 | 5/5 |
| 2 | 0.680026 | 0.330690 | -0.349336 | 5/5 |

The completed upstream sweep trained independent original/protected models for each seed and epsilon. The subsequent evaluator loads those saved models and does not refit them; its historical `attacker_training: false` flag describes that evaluator stage, not the upstream training sweep. Five seeds share one dataset split. Epsilon is per feature, not certified user-level DP.

## Temporal — MATP-v3 adaptive Siamese-GRU

| Profile | Baseline test F1 | Protected test F1 | Delta | Baseline ROC-AUC | Protected ROC-AUC |
|---|---:|---:|---:|---:|---:|
| mild | 0.852711 | 0.855941 | +0.003229 | 0.918304 | 0.922088 |
| moderate | 0.852711 | 0.855577 | +0.002866 | 0.918304 | 0.920174 |
| strong | 0.852711 | 0.849383 | -0.003329 | 0.918304 | 0.918869 |

Interpretation: the five-seed adaptive GRU experiment is complete, but MATP-v3 produces negligible or no improvement against this attacker. This is distinct from the legacy AR(1) timestamp-fingerprint evaluation.

## Provenance

- Completed run manifest: `results/pipeline_runs/full_experiment_20261229_165458/run_manifest.json`
- Stylometric report: `results/evaluation/stylometric_linksocial/stylometric_linksocial_report.json`
- Metadata adaptive report: `results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_report.json`
- Temporal MATP-v3 GRU report: `results/evaluation/temporal_matp_v3_gru/multi_profile_comparison.json`

No raw predictions, trained models, source artifacts, ILI inputs or historical reports were modified.
