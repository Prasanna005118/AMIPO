# Baseline 1 — ALISON-Informed Stylometric Obfuscation

## Source and adaptation status
**Source:** Xing et al., “ALISON: Fast and Effective Stylometric Authorship Obfuscation,” AAAI 2024, DOI `10.1609/aaai.v38i17.29901`.  
**AMIPO classification:** matched adaptation, not direct reproduction.

The AMIPO implementation is a CPU-friendly attribution-guided lexical obfuscation using WordNet substitutions. It is not the source paper's neural Integrated-Gradients pipeline. It was applied to LINKSOCIAL profile biographies.

## Implemented mechanism
The implementation uses character n-gram authorship evidence, class-conditional feature contributions/salience and guided lexical changes. WordNet is the default CPU/offline replacement backend; a local synonym fallback is used when WordNet data are unavailable. A masked-language-model replacement backend is optional and requires a model download. This is an ALISON-informed adaptation, not the original neural Integrated-Gradients implementation.

## Data and execution
- Input: `data/cross_platform/linksocial/profiles.parquet` (23,187 rows).
- Authors selected: 100.
- Method-specific split: 200 training rows, 0 validation rows, 100 test rows; 2 training documents per author (min=max=2).
- Output: `results/evaluation/published_baselines/stylometric_alison_adaptation/profiles_obfuscated.parquet`.
- Replacement backend: WordNet.

## Obfuscation diagnostics
| Metric | Result |
|---|---:|
| Mean text length before | 139.73 |
| Mean text length after | 149.4967 |
| Changed-text fraction | 0.5667 |
| Test changed-text fraction | 0.59 |
| Frozen author-attribution accuracy before | 0.66 |
| Frozen author-attribution accuracy after | 0.63 |

This is a 3 percentage-point absolute reduction in the closed-set attribution diagnostic on the selected sample. It is not evidence of a comparable reduction in cross-platform identity linkage.

## LINKSOCIAL cross-platform verification
The initial obfuscated artifact covered only 300 profiles. Direct use with the full LINKSOCIAL evaluator failed its alignment check because original and protected profile populations did not match. The correction created `profiles_obfuscated_full.parquet` by copying the original 23,187-row profile table and replacing bios only for matching `profile_file` keys in the 300-profile ALISON subset. This preserves identity/split mapping and all non-target rows. It is a **partial-coverage** evaluation: 300 transformed, 22,887 unchanged.

Original baseline:
- Accuracy 0.7519157; balanced accuracy 0.7219109; precision 0.6268529; recall 0.6318966; F1 0.6293646; ROC-AUC 0.8074618; PR-AUC 0.7523229.

Frozen attacker on protected text:
- Accuracy 0.7517241; balanced accuracy 0.7214080; precision 0.6268571; recall 0.6304598; F1 0.6286533; ROC-AUC 0.8065619; PR-AUC 0.7512305.

Adaptive attacker on protected text:
- Accuracy 0.7454981; balanced accuracy 0.7188937; precision 0.6135172; recall 0.6390805; F1 0.6260380; ROC-AUC 0.8071820; PR-AUC 0.7518004.

Text similarity diagnostics: character cosine ROC-AUC 0.6540960 / PR-AUC 0.6643942; word cosine ROC-AUC 0.6856006 / PR-AUC 0.6215354.

## Interpretation
The lexical transformation visibly changes many bios and slightly lowers closed-set author-attribution accuracy, but the LINKSOCIAL cross-platform verification metrics barely move. Adaptive ROC-AUC is effectively unchanged relative to original. The experiment does not support a meaningful cross-platform privacy improvement claim.

## Failures and fixes
1. LogisticRegression was initially called with unsupported `n_jobs`; removing that argument fixed the run.
2. The first cross-platform evaluation attempt rejected the 300-row protected subset because the evaluator checks profile identity/split alignment. The aligned full-table merge fixed the schema/alignment issue without pretending that all profiles were transformed.
3. A deprecation FutureWarning was non-fatal; it should not be described as a failed run.

## Limitations
- Not the original ALISON neural attribution/gradient method.
- Short LINKSOCIAL bios and only two training documents per author in the small attribution experiment.
- WordNet substitutions may change meaning; semantic preservation was not established.
- The 100-author closed-set split differs from LINKSOCIAL's identity-disjoint pair-verification split.
- Only 300/23,187 profiles were transformed in the full-table verification run.

## Paper-use recommendation
Report the 100-author attribution result as a limited stylometric diagnostic and the full-table verification result as partial-coverage cross-platform evidence. The main finding is that lexical changes did not translate into meaningful reduction in cross-platform linkability. Do not report the 0.66→0.63 attribution change as if it were the LINKSOCIAL pair-attacker result.
