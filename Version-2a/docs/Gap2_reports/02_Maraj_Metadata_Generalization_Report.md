# Baseline 2 — Maraj-Inspired MLP Profile Generalization

## Source and adaptation status
**Source:** “Privacy-Preserving User Profiling Using MLP-Based Data Generalization,” *Applied Sciences* 16(2), 848 (2026), DOI `10.3390/app16020848`.  
**AMIPO classification:** matched adaptation, not direct reproduction.

The source method's specified generalized-category formulation was adapted into training-only profile clustering and pseudo-category generalization. The output is profile-level, not a pairwise metadata feature table.

## Implemented mechanism
Profile quasi-identifiers are processed using training-only statistics. The adaptation learns 64 profile clusters/pseudo-categories and uses an MLP-based mapping to generalized groups. The resulting group code is a learned profile-level generalization label. It is not itself a formal anonymity mechanism or a guarantee against all auxiliary-information attacks.

## Data and execution
- Input: `data/cross_platform/linksocial/profiles.parquet`.
- Rows: 23,187.
- Training rows: 16,230.
- Identities: 7,729.
- Training-derived clusters: 64.
- Predicted generalized groups: 64.
- Target k: 5.
- Output: `results/evaluation/published_baselines/metadata_maraj_mlp_generalization/profiles_generalized.parquet`.
- Actual group column: `maraj_generalized_group`.

## Group-size diagnostics
Overall distinct-identity group sizes (64 groups): count 64; mean 359.5; standard deviation 279.7083; minimum 34; 5th percentile 58.35; 25th percentile 155.5; median 259; 75th percentile 525.75; 95th percentile 780.7; maximum 1,548. No overall group fell below k=5.

Split-specific group-size diagnostics:
- Test: 63 groups; mean 54.84; standard deviation 42.51; min 4; median 41; max 225; one group below 5.
- Train: 64 groups; mean 251.66; standard deviation 195.09; min 23; median 179.5; max 1,085; no group below 5.
- Validation: 64 groups; mean 53.86; standard deviation 43.69; min 1; median 38.5; max 238; two groups below 5.

Training-assigned group-size metadata across rows: count 23,187; mean 398.0689; standard deviation 237.6140; min 24; 25th percentile 204; median 418; 75th percentile 497; max 1,046. The stored generalization k value was 5 for all 23,187 rows.

## Interpretation
The group assignment is consistent with a training-derived grouping procedure and the overall group sizes exceed five. However, split-specific counts include groups smaller than five. The result must not be described as a formal global k-anonymity guarantee. The fact that a training-side group-size field is at least 24 does not establish that every split-specific released equivalence class has five or more distinct identities under every attacker view.

## Evaluation gaps
- No compatible metadata attacker evaluation was completed. The existing `MetadataAttacker` expects `data/metadata/metadata_v2.csv`, a pair-classification dataset, whereas Maraj's output is a profile-level generalized table.
- No profile representation distortion or downstream profile utility metric was measured.
- Identity and split columns exist for evaluation but must not be used as attacker input features.
- The 64 cluster pseudo-categories are a project adaptation, not the source paper's exact generalized-category implementation.

## Implementation issue and fix
The initial type handling used a `dtype == object` check, which did not catch pandas StringDtype columns. It was corrected using `is_object_dtype` and `is_string_dtype`. A later evaluation script also assumed the group field was named `generalized_group`; the actual column is `maraj_generalized_group`.

## Paper-use recommendation
Include this as a partially evaluated profile-generalization reference. Report the cluster/group-size distributions and explicitly state that no compatible attacker or profile-utility distortion evaluation was completed. Do not place it in a table as a complete privacy–utility result and do not claim formal k-anonymity.
