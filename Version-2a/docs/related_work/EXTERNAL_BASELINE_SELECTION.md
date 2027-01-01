# AMIPO External Baseline Selection (ACEP)

**Decision date:** 31 December 2026  
**Status:** provisional shortlist approved for implementation planning; no baseline is implemented by this file.

## Selection decisions

| Family | First candidate | Comparison class | Reason | Main feasibility risk |
|---|---|---|---|---|
| Stylometric | ALISON (Xing et al., AAAI 2024) | Matched adaptation | Public code and direct authorship-obfuscation objective. | Short bios may not meet text length/language assumptions; evaluate text utility and obfuscation detectability. |
| Metadata/profile | MLP-based data generalization (Maraj et al., 2026) | Matched adaptation | Generalizes heterogeneous user-profile attributes and includes behavior/profile privacy. | Source paper's data and small curated examples differ from AMIPO's 37 numeric profile features; implement a documented adaptation, not a claimed reproduction. |
| Temporal | Local Preferential Anonymity (Zhang et al., 2023) | Matched adaptation | Designed for trajectory publication; suppression, splitting and dummy trajectories are explicit protection operations. | Original utility objectives are location/trajectory publication measures; keep those separate from AMIPO's temporal prediction utility. |
| Behavioural | Pattern-Preserving k-Anonymization of Sequences (Pensa et al., 2008) | Matched adaptation | Direct sequence transformation designed to reduce sequence disclosure while preserving pattern utility. | Verify the semantics of AMIPO's behavioural sequences; use only if the record/unit mapping is valid. |
| Cross-platform | k-anonymity countermeasure (Shen et al., WWW 2014 Companion) | Matched adaptation | Explicitly designed to defend against user identity linkage across OSNs. | Original cross-OSN feature setting differs from LINKSOCIAL; disclose transformation and candidate-set adaptations. |
| Joint multimodal | No confirmed direct matched baseline yet. PAMRL (2025) and AdvUGCG (2026) are contextual/adaptation candidates. | Contextual first; adaptation only after feasibility audit | PAMRL's privacy attack is membership inference on text-image/audio-visual tasks; AdvUGCG generates text/image UGC to disrupt cross-platform linkage. | AMIPO's current representation is not the same media/task setup. Do not force an invalid direct comparison. |

## Framework-level comparators (not protector implementations)

- **CPRS (Alam et al., ACM Hypertext 2025):** mandatory comparator for multi-dimensional social-network risk assessment and aggregated risk scoring.
- **SopriBench / Argus (Peng et al., 2026):** mandatory comparator for cumulative user-level multimodal social-media privacy leakage.
- **MultiPriv (Sun et al., ICML 2026):** comparator for individual-level privacy reasoning and cross-image/chained inference.
- **Maraj et al. (2026):** comparator for heterogeneous user-profile generalization and re-identification risk.
- **Jia et al. (2025):** comparator for identity risk from multidimensional low-sensitivity interaction behaviour.

These should be described in Related Work and the novelty discussion. They are not automatically reusable code baselines.

## Implementation order

1. **ALISON** — inspect repository and licence, determine text preprocessing and minimum viable input, then implement in `baselines/published/stylometric/alison/`.
2. **Shen et al. k-anonymity** — translate the published feature-hiding/greedy formulation into a self-contained implementation under `baselines/published/cross_platform/shen_2014/`; preserve original and adapted protocols.
3. **LPA trajectory anonymization** — implement under `baselines/published/temporal/lpa_2023/`; record suppression/splitting/dummy operations and evaluate original trajectory utility plus ACEP utility.
4. **Pattern-preserving sequence k-anonymity** — implement under `baselines/published/behavioural/pensa_2008/` only after validating behavioural sequence semantics.
5. **MLP user-profile generalization** — implement under `baselines/published/metadata/maraj_2026/` as a declared adaptation; document the paper's small/curated data limitations.
6. **Joint multimodal baseline** — do not implement until a compatible method/data/task pairing is selected. PAMRL and AdvUGCG are not direct drop-in baselines.

## ACEP comparison contract

Each matched comparison should have:

- identical source records and identity-disjoint splits for the compared arms;
- no test-set tuning; all hyperparameter selection on training/validation only;
- the same target label and evaluation unit within each family;
- the same frozen attacker on the original and transformed arms, followed by a separately reported adaptive-attacker evaluation;
- family-specific privacy metrics and utility metrics;
- seed list, software versions, config, commit hash, source-paper citation and output artifacts recorded;
- transformation failure rate and invalid/missing record counts;
- runtime and memory where feasible.

Preserve source-paper metrics as a separate **original-protocol reproduction**. ACEP metrics are a separate **matched evaluation**. Never combine them into one leaderboard.

## Stopping / acceptance rule

A baseline is accepted as a valid matched comparison only after:

1. its input assumptions match or a defensible adaptation is documented;
2. its transformation is applied without label leakage;
3. record identity/order/split alignment is verified;
4. utility is measured on the correct unit;
5. the same family-specific attacker evaluates baseline and AMIPO outputs;
6. the method's limitations and source-protocol differences are recorded.

If these conditions cannot be met, downgrade the baseline to contextual comparison rather than forcing a numerical comparison.
