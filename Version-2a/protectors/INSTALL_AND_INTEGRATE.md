# Install and integrate

Extract into `~/Desktop/AMIPO/Version-2a` so paths land under `protectors/research/`, `tests/`, and `configs/`. Inspect same-named existing research files before replacing; merge intentionally. Existing `protectors/base.py`, `numeric.py`, and `v1/` are not included or overwritten.

```fish
cd ~/Desktop/AMIPO/Version-2a
source amipo/bin/activate.fish
pip install numpy pandas
# PyTorch is required only for the two adversarial modules.
python -m unittest discover -s tests -p 'test_research_protectors.py' -v
```

Before applying to real data:
1. Map columns from the actual dataset schema.
2. Exclude `pair_id`, `identity_id`, `user_id`, labels, split names, usernames, and bookkeeping fields.
3. Define valid numeric bounds and total epsilon allocation for metadata LDP.
4. Group and order temporal/behavioral sequences correctly.
5. Train adversarial protectors on training data only; use validation for model selection.
6. Re-evaluate using all six frozen attackers and central ILI.
7. Measure task-specific utility. A reduced attacker score alone is not sufficient evidence.

The modules are research starting implementations and have not been run against the user's full Version-2a environment or datasets.
