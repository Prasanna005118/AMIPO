# Implementation status — generated from the supplied source archive

## Completed in this patch
- Phase 4 central evaluator, classification/ranking metrics, baselines, normalized leakage, alpha sweep, bootstrap intervals, CSV/JSON output.
- Manifest-driven primary attacker selection and explicit warnings for provisional entries and ranking coverage.
- Phase 5 protector interface and numeric Gaussian-noise, feature-dropout and quantization implementations.
- Phase 6 feature-distortion diagnostics.
- Phase 7 repeatable Phase-4 alpha/aggregation experiment runner with run settings record.
- Phase 8 initial ILI unit tests.

## Verified
- Python compilation passed for the project.
- `pytest -q`: 4 tests passed.

## Not verified / still requires the user's local data and outputs
- The supplied archive intentionally excluded `data/` and `results/`. Therefore the evaluator has not been run against real attacker predictions from this archive.
- Artifact paths in `experiments/configs/attacker_evaluation.json` are based on the known run history and source-code output conventions. If a path differs locally, edit that manifest entry; missing paths are reported.
- Behavioural family selection remains provisional because HMM classification and full-gallery temporal fingerprint retrieval are not interchangeable.
- Protected-input adapters are not yet integrated into the six attacker implementations. Phase 6 currently creates protected numeric feature artifacts and quantifies feature distortion; it does not claim a completed baseline-versus-protected attacker comparison.
- The protector algorithms are initial experimental baselines, not a literature-validated final protector suite.
- A hierarchical bootstrap for the complete ILI across family and dataset strata, plus formal statistical comparisons between protectors, remains necessary before publication claims.

The source archive is preserved; this patch adds files and updates `requirements.txt` without deleting the existing attacker implementations or experiment scripts.
