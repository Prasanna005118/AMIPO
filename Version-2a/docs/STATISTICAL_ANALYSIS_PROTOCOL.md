# AMIPO Statistical Analysis Protocol — Gap 3

## Scope
This protocol specifies uncertainty estimation and paired comparisons. It does not make incompatible tasks comparable merely because they share metric names.

## Repeated-run design
1. Freeze data version, identity splits, test identities, query IDs, candidate galleries, ground truth, feature schema, attacker architecture, hyperparameters, stopping rule and metric implementation.
2. Use at least five prespecified seeds as an initial check (11, 23, 37, 51, 79). Increase seeds if intervals are wide or conclusions vary.
3. For every seed, evaluate baseline and protected arms on matched evaluation units. Keep test identities, queries and candidate sets identical.
4. Save per-unit predictions/rankings as well as aggregate metrics.
5. Record seed, split/data hashes, model/config hashes, command, software versions and output paths.

## IC
Preserve the established distinction: Logistic Regression validation search selects candidates; CatBoost is evaluated only on prespecified finalists. Do not label every CSV frontier point as a CatBoost result. Compare unrestricted IC, balanced IC, SAD and Combined only where task, queries, candidates and labels match. For adaptive ranking report MAP, MRR, P@1 and query coverage. Keep frozen and adaptive results separate.

## Multimodal
Compare original/protected representations on matched identities and units. Distinguish frozen attackers (same trained attacker applied to both) from adaptive attackers (retrained on protected data). Include multiple architectures only where comparison is valid for both arms. Report modality-level results only where feature definitions and evaluation units align.

## Statistics
Primary estimate is paired protected-minus-baseline difference. Report per-arm mean and 95% CI, paired difference and 95% CI, seed count, matched-unit count, Cohen's dz where defined, exact Wilcoxon signed-rank p and paired sign-flip permutation p. Resample seeds as clusters and, when unit IDs exist, resample matched units within sampled seeds. For ranking the independent unit is query; for identity leakage use identity clusters. Do not independently bootstrap dependent pairs sharing identities. Apply Holm correction to prespecified primary tests; BH may be used for a clearly labelled exploratory family.

## Interpretation
Five seeds are preliminary and low-powered. Nonsignificance is not equivalence. Repeated training seeds on one fixed split do not establish split robustness. Interpret privacy alongside utility and adaptive attacker results. Existing single-run artifacts are not repeated-seed evidence.

## Aggregator input
CSV columns: `seed,arm,metric,value` and optional `unit_id`. Use separate CSVs for compatible evaluation families. `unit_id` should be the matched independent unit (query ID or identity ID). The supplied `run_statistical_validation.py` aggregates repeated-run outputs; it does not retrain models or generate matched predictions.
