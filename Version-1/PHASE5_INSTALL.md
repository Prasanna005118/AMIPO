# AMIPO Phase 5 installation

This package overlays Phase 5 files onto the already verified AMIPO Phase 4 project.

It does not replace the existing Phase 1-4 implementation.

Included:
- src/features/multimodal.py
- src/attackers/multimodal.py
- tests/test_phase5.py
- notebooks/05_multimodal_attacker.ipynb

After extraction, run the complete regression suite:

    python -m unittest discover -s tests -p "test_*.py" -v

Expected after the Phase 5 tests are installed:

    Ran 22 tests
    OK
