# Baseline 6 — Jaiswal & Mower Provost-Inspired Adversarial Multimodal Representation

## Source and adaptation status
**Source:** Jaiswal & Mower Provost, “Privacy Enhanced Multimodal Neural Representations for Emotion Recognition,” AAAI 2020.  
**AMIPO classification:** matched adaptation, not direct reproduction; **preliminary evidence only**.

The source paper treats gender as the private attribute and emotion recognition as the utility task. AMIPO adapts the adversarial representation-learning idea by using identity as the private target and platform classification as a limited utility proxy. Its modality blocks and dataset also differ from the source paper.

## Implemented mechanism
Each configured modality block has its own encoder; the encoded blocks are concatenated and fused into a 32D representation. A platform classification head provides the utility proxy, while an identity adversary is connected through gradient reversal. Feature imputation and scaling are fitted on training data. The adversary is trained only on training identities; held-out identities are assessed with open-set cross-platform cosine similarity.

## Input and representation
- Input: `data/multimodal/xsitetraj_features.parquet`.
- Rows: 27,607; train 19,334; validation 4,181; test 4,092.
- Training identities: 14,104.
- Platform classes: Facebook, Foursquare, Twitter.
- Feature blocks: temporal, spatial, mobility and activity.
- Embedding dimension: 32.
- Outputs: `multimodal_privacy_embeddings.parquet` and `model.pt` under `results/evaluation/published_baselines/multimodal_jaiswal_adversarial_adaptation/`.

Rows missing one or more selected modality blocks were imputed using training-set medians.

## Recorded utility and privacy proxies
Platform classification accuracy:
- Train: 0.7575773.
- Validation: 0.7589094.
- Test: 0.7380254.

Held-out cross-platform cosine-linkability proxy:
- Original representation ROC-AUC: 0.5428653.
- Privacy representation ROC-AUC: 0.4710770.
- Original average precision: 0.5534152.
- Privacy average precision: 0.4825573.
- Positive pairs: 1,232; negative pairs: 1,232.

These are open-set cosine-similarity diagnostics. They are not directly comparable to LINKSOCIAL binary pair-classification or MAP/MRR ranking metrics.

## Training reliability concern
The recorded training loss became unstable and spiked sharply in later epochs (including very large spikes around epochs 29–30). This makes the learned representation and its apparent privacy effect unreliable as a confirmed result. The output also showed representation-quality concerns in related diagnostics: 19 of 32 dimensions active and 13 persistently inactive, with platform-dependent embedding magnitudes. These are warnings about representation behavior, not proof of privacy or utility.

## Limitations
- Training instability prevents treating the result as confirmed.
- Private/utility labels differ from the source paper.
- Modality streams and datasets differ from the source.
- Platform classification is only a limited utility proxy.
- Cosine linkability is a diagnostic and not equivalent to LINKSOCIAL ranking or pair classification.
- The attacker is trained on training identities; test identities are unseen and assessed using open-set pair similarity.

## Paper-use recommendation
Keep this adaptation in the implementation record and limitations/future-work discussion. If included in the main baseline table, mark it “preliminary—not included in confirmed comparisons.” Do not state that the method conclusively protects identity or preserves multimodal utility. No further rerun is required for Gap 2 closure if the evidence tier is clearly disclosed.
