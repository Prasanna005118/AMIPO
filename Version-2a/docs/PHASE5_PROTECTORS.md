# AMIPO Phase 5 — Protector implementations

## Version-1 baseline implementations

The V1 project report documents a TextProtector with an offline/test fallback and optional translation round-trip, metadata masking/generalization/coarsening, temporal rounding/generalization/perturbation, behavioural coarsening/noise/aggregation/removal, and representation-level cross-platform protection. The report does not specify every original algorithm or parameter; these modules reproduce the documented mechanisms, not an unverifiable bit-for-bit copy of the old code.

- `protectors/v1/text.py`: offline deterministic fallback, optional Hugging Face translation round-trip, token overlap and length utility.
- `protectors/v1/metadata.py`: remove, mask, categorical mapping/generalization, numeric quantile coarsening, timestamp and string-location coarsening, controlled numeric noise.
- `protectors/v1/temporal.py`: timestamp flooring/rounding, controlled timestamp perturbation, time-bucket aggregation.
- `protectors/v1/behavioral.py`: feature coarsening, noise, removal/dropout, within-column random perturbation.
- `protectors/v1/cross_platform.py`: quantization, perturbation, and feature permutation on declared representation columns.
- `protectors/v1/multimodal.py`: composition wrapper for per-modality protectors.

Run a V1 protector:

```bash
python -m scripts.protect_v1 --input data/input.csv --output results/protected.csv --config protectors/v1/config_metadata.json
```

Edit the JSON config's field names to match the input. Do not apply generic feature transformations to IDs, labels, split indicators, or identity/ground-truth columns.

## Research-backed mechanisms implemented in this patch

| Mechanism | Paper / source | Code | Scope and caveat |
|---|---|---|---|
| Categorical randomized response (local DP) | Warner, “Randomized Response: A Survey Technique for Eliminating Evasive Answer Bias” (1965), DOI 10.1080/01621459.1965.10480775 | `protectors/research/metadata_ldp.py` | Per-record epsilon-LDP for declared finite categorical domains; composition across multiple released fields must be accounted for. |
| Planar-Laplace geo-indistinguishability | Andrés et al., “Geo-indistinguishability: Differential Privacy for Location-Based Systems,” CCS 2013, DOI 10.1145/2508859.2516735 | `protectors/research/geo_indistinguishable.py` | Requires projected metric coordinates (metres), not raw latitude/longitude. Use only when the dataset contains coordinates. |
| Correlated temporal perturbation | Motivated by trajectory privacy under temporal correlations; e.g. “Protecting the Moving User’s Locations by Combining Differential Privacy and k-Anonymity under Temporal Correlations in Wireless Networks” (2021) | `protectors/research/temporal_correlated.py` | AR(1) sequence noise is an experimental baseline inspired by the problem setting, not a faithful reproduction of that paper and not a DP guarantee. |
| Adversarial representation learning | Research direction: identity-adversarial representation learning | `protectors/research/cross_platform_adversarial.py` | PyTorch encoder with gradient-reversal identity head and optional utility head. Requires training on AMIPO's train split only and separate held-out attacker evaluation. Not a formal privacy guarantee. |

Run research CSV mechanisms:

```bash
python -m scripts.protect_research --input data/input.csv --output results/protected.csv --config protectors/research/config_categorical_rr.json
```

## Text research implementations deliberately not mislabeled

The following papers are strong candidates, but this patch does not pretend the V1 offline text fallback implements them:

- Fisher et al., “StyleRemix: Interpretable Authorship Obfuscation via Distillation and Perturbation of Style Elements,” EMNLP 2024, https://aclanthology.org/2024.emnlp-main.241/ . The method uses style-specific LoRA modules. Integrate the authors' released repository/checkpoints as an optional backend after pinning its dependencies and verifying its input/output interface.
- Xing et al., “ALISON: Fast and Effective Stylometric Authorship Obfuscation,” AAAI 2024, DOI 10.1609/aaai.v38i17.29901, https://github.com/EricX003/ALISON . Integrate the original implementation and its training/evaluation requirements rather than approximating it with synonym replacement.
- Bo et al., “ER-AE: Differentially Private Text Generation for Authorship Anonymization,” NAACL 2021, https://aclanthology.org/2021.naacl-main.314/ . This requires a dedicated model/training pipeline; it is not a drop-in text transform.

## Scientific controls

1. Fit quantile boundaries, scalers, vocabulary/domain mappings, and adversarial models on training data only. Apply frozen transforms to validation/test.
2. Preserve row order and split membership. Exclude identity labels and ground-truth pair labels from protector input.
3. Fix and record seeds, parameters, package versions, changed columns, and source dataset.
4. Evaluate every protector against all six attacker families. Report attacker metrics, ILI (min/mean/max aggregation), utility, and confidence intervals.
5. Do not call Gaussian/AR(1) noise “differential privacy” without a defined privacy unit, adjacency, sensitivity, epsilon/delta, and composition accountant.
6. Compare a protector to the unprotected baseline and include a no-op/control condition.
