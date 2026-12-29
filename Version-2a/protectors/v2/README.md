# AMIPO field-aware protector experiment

This script runs a first controlled bio/location protector experiment on the existing LINKSOCIAL dataset.
It preserves `username`, `full_name`, and the existing username/full-name-derived `bigrams` column.
It adds separate bio word/character/bigram similarity features and retrains CatBoost on transformed profiles.

## Copy into AMIPO

Copy `run_field_aware_protector.py` to the AMIPO project root (or run it from the project root with its path).

## Dependencies

```fish
python -m pip install -U pandas pyarrow numpy scikit-learn catboost
```

For rewriting mode, install Ollama separately, pull a small model, and ensure `ollama run` works:

```fish
ollama pull qwen2.5:1.5b
```

## Run the inexpensive deterministic baselines first

```fish
python run_field_aware_protector.py --bio-mode normalize --location-level state
python run_field_aware_protector.py --bio-mode generalize --location-level state --output-dir results/protectors/field_aware/generalize_state
```

## Run best-of-N bio rewriting on a small sample

```fish
python run_field_aware_protector.py --bio-mode rewrite --location-level state --max-rewrite-bios 20 --rewrite-n 4 --output-dir results/protectors/field_aware/rewrite20_state
```

After timing and inspecting the 20-bio output, scale to 200:

```fish
python run_field_aware_protector.py --bio-mode rewrite --location-level state --max-rewrite-bios 200 --rewrite-n 4 --output-dir results/protectors/field_aware/rewrite200_state
```

## Important compatibility contract

- Expects `data/cross_platform/linksocial/profiles.parquet` and `identity_pairs.parquet`.
- Expects pair columns `row_a`, `row_b`, `identity_a`, `platform_pair`, `label`, and `split`; `row_a` and `row_b` are positional indices into `profiles.parquet`.
- Imports the existing `scripts.prepare_linksocial.pair_features` function from the AMIPO project root.
- If the actual pair schema differs, adapt the two row-index lookups in `build_features`; do not silently map by identity IDs.
- The script retrains CatBoost on transformed profiles. It does not yet implement the full frozen-attacker comparison or per-token occlusion experiment.
- The current `bigrams` column is not bio-derived. `bio_bigrams` is generated separately for the bio surrogate features.
- The current rewrite selection uses a simple length sanity guard, not a MiniLM semantic floor or attacker-guided best-of-N selection. That is intentionally the first runnable benchmark; the next iteration should add a semantic encoder and select candidates using a train-only bio surrogate.
