# Paired temporal fingerprint evaluation

- Common valid profiles: 26905
- Original validation-selected method: `energy`
- Protected validation-selected method: `wasserstein`

| Method | Original MAP/MRR | Protected MAP/MRR | Original P@1 | Protected P@1 |
|---|---:|---:|---:|---:|
| ks | 0.0159 | 0.0157 | 0.0020 | 0.0016 |
| wasserstein | 0.0163 | 0.0164 | 0.0016 | 0.0020 |
| energy | 0.0160 | 0.0160 | 0.0020 | 0.0020 |
| hour_js | 0.0158 | 0.0159 | 0.0016 | 0.0016 |
| weekday_js | 0.0179 | 0.0179 | 0.0033 | 0.0033 |
| rank_fusion | 0.0167 | 0.0166 | 0.0037 | 0.0037 |

MAP equals MRR because each query has one relevant identity.

Do not merge these results into Phase 4 ILI until compatibility is verified.
