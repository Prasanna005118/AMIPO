# AMIPO model persistence overlay

This overlay adds `src/utils/model_io.py` and a unit test. It does not replace
any Phase 1-6 attacker code.

The persistence layer saves the **complete fitted attacker object**, not only
its underlying estimator. This is important because AMIPO attackers also own
fitted feature extractors, vocabularies/scalers, label encoders, and learned
feature schemas.

Each `.joblib` artifact receives a `.json` sidecar containing reproducibility
metadata and user-supplied experiment metadata.

Only load model artifacts that were produced by this project and stored in the
trusted AMIPO Drive directory: joblib/pickle loading can execute Python code.
