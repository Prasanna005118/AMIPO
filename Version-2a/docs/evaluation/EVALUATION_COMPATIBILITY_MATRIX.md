# AMIPO Evaluation Compatibility Matrix

This matrix defines initial comparison boundaries. Entries are provisional until artifact and split checks pass.

| Experiment | Track | Same-task comparisons | Do not combine with |
|---|---|---|---|
| Temporal AR(1) Siamese-GRU | A1 | MATP-v3 Siamese-GRU only if dataset, pair generation, splits, and attacker protocol match | Behavioural sequence task; ranking; metadata |
| Temporal MATP-v3 Siamese-GRU | A1 | AR(1) only after matching pair/evaluation-unit audit | Behavioural sequence task; ranking; metadata |
| Behavioural sequence attacker | A2 | Other behavioural sequence protections using same pair construction | A1 merely because source dataset overlaps |
| Stylometric LINKSOCIAL bio attacker v2 | A3 | Other bio-only pairwise stylometric evaluations on same LINKSOCIAL pairs | LINKSOCIAL IC numeric pair-feature task |
| LINKSOCIAL IC | B | IC protection variants with same pair IDs; ranking only with same query/candidate construction | Bio-only stylometric attacker |
| Metadata FA-LDP | C | Same metadata features, identities, split, attacker and perturbation protocol | Temporal, text, or multimodal tracks |
| Multimodal attacker | D | Multimodal variants with same representation and evaluation rows | Single-modality tracks |
| Temporal retrieval | E | Retrieval experiments with same query/gallery/candidate construction | Pair classification tracks |

## Cross-track synthesis

Cross-track synthesis may discuss qualitative patterns and trade-offs, but must not average raw metrics across tracks. A global privacy index is prohibited until each component has a documented normalisation, direction, threat-model interpretation, and missing-evidence policy.
