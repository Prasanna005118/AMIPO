# AMIPO New Research Protectors

Drop-in research pack for the six selected protector directions. Does not modify attackers, data, ILI, or existing V1 protectors.

## Included
- `text_anonymizer.py`: configurable stylometric normalization plus optional pluggable rewrite backend. This is not a reproduction of ALISON or PbT.
- `metadata_ldp.py`: bounded numeric Laplace mechanism and categorical randomized response. Guarantees require correct bounds, privacy-unit definition, and epsilon composition.
- `temporal_correlated.py`: AR(1) correlated timestamp/temporal perturbation. Not formal DP.
- `behavioral_sequence.py`: event-sequence perturbation with approximate moment preservation. Not formal DP.
- `cross_platform_adversarial.py`: PyTorch encoder trained with a pair-task head and identity adversary.
- `multimodal_adversarial.py`: PyTorch modality-specific encoders, fusion, utility head, and identity adversary.

## Install
Core: `pip install numpy pandas`
Adversarial modules: `pip install torch`
Tests: `python -m unittest discover -s tests -v`

## Experimental safeguards
Never transform `pair_id`, identity labels, split labels, target labels, or evaluation bookkeeping. Fit learned protectors on training data only. Preserve original inputs and write protected outputs to new paths. Re-run the frozen attacker suite and report per-attacker metrics, ILI, and modality-appropriate utility.

The current project schemas are not embedded; map actual feature columns explicitly before applying these protectors. These implementations are initial working mechanisms, not validated claims of privacy effectiveness.
