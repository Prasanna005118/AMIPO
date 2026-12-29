# AMIPO Phase 6 — Adaptive Attacker Pool

Overlay these files onto the verified AMIPO Phase 5 project. Do not replace the whole project with this package.

Added:
- `src/adaptive/__init__.py`
- `src/adaptive/pool.py`
- `src/adaptive/adaptive_attacker.py`
- `tests/test_phase6.py`
- `notebooks/06_adaptive_attacker.ipynb`

The pool is representation-agnostic. Each attacker is registered with a factory and two adapters: one for fitting and one for evaluation. This lets an existing or previously unseen attacker use its own input representation while the adaptive layer receives one normalized result schema.

The `confidence` field is deliberately documented as a measured-score proxy, not a calibrated probability.
