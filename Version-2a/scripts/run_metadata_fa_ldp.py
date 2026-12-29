#!/usr/bin/env python3
"""FA-LDP metadata protector experiment for AMIPO.

Runs an original-data baseline and three protected-data experiments.
Numeric features use bounded Laplace noise; binary features use
k-ary randomized response over the fixed domain {0, 1}.

IMPORTANT:
- epsilon is PER FEATURE, not the total record-level budget.
- The basic sequential-composition upper bound is 29*epsilon_numeric
  + 8*epsilon_binary (37*epsilon when both are equal).
- Bounds are estimated from TRAIN ONLY. This is an experimental
  implementation, not a formal end-to-end DP certification.
- pair_id, split and label are retained for evaluation and excluded
  from model inputs. Do not publish pair_id in a released dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from catboost import CatBoostClassifier
except ImportError as exc:
    raise SystemExit("CatBoost is required. Install it with: pip install catboost") from exc


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/metadata/metadata_v2.csv"
DEFAULT_OUTPUT = ROOT / "results/protectors/research/metadata_fa_ldp"

IDENTIFIERS = ["pair_id", "split", "label"]
BINARY_COLUMNS = [
    "gh_has_blog",
    "gh_has_company",
    "gh_has_location",
    "md_discoverable",
    "md_locked",
    "gh_has_display_name",
    "md_has_display_name",
    "md_has_status_date",
]
EPSILONS = [0.5, 1.0, 2.0]


def metrics(y_true, y_pred, y_score):
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    result["roc_auc"] = (
        float(roc_auc_score(y_true, y_score))
        if len(np.unique(y_true)) == 2 else None
    )
    return result


def make_model(name, seed):
    if name == "catboost":
        return CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.04,
            loss_function="Logloss",
            eval_metric="F1",
            random_seed=seed,
            thread_count=4,
            auto_class_weights="Balanced",
            verbose=False,
            allow_writing_files=False,
        )
    if name == "logistic_regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1500, class_weight="balanced", random_state=seed
            )),
        ])
    if name == "random_forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=4,
                random_state=seed,
            )),
        ])
    raise ValueError(name)


def scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def fit_evaluate(frame, features, model_name, seed, output_dir, run_name):
    train = frame[frame["split"] == "train"]
    val = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]

    x_train, y_train = train[features], train["label"].astype(int)
    x_val, y_val = val[features], val["label"].astype(int)
    x_test, y_test = test[features], test["label"].astype(int)

    model = make_model(model_name, seed)
    if model_name == "catboost":
        model.fit(x_train, y_train, eval_set=(x_val, y_val), verbose=False)
    else:
        model.fit(x_train, y_train)

    model_dir = output_dir / "models" / run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{model_name}.cbm" if model_name == "catboost" else model_dir / f"{model_name}.joblib"

    if model_name == "catboost":
        model.save_model(str(model_path))
    else:
        import joblib
        joblib.dump(model, model_path)

    rows = []
    for split_name, x, y in [
        ("validation", x_val, y_val),
        ("test", x_test, y_test),
    ]:
        prob = scores(model, x)
        pred = (prob >= 0.5).astype(int)
        row = {
            "run": run_name,
            "model": model_name,
            "split": split_name,
            **metrics(y, pred, prob),
        }
        rows.append(row)
    return rows


def fit_train_bounds(train, numeric_columns):
    bounds = {}
    for col in numeric_columns:
        values = pd.to_numeric(train[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if col == "md_last_status_age_days":
            values = values[values != -1]
        if values.empty:
            raise ValueError(f"No usable training values for {col}")
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            # Constant features have zero sensitivity in this training split.
            hi = lo + 1e-12
        bounds[col] = [lo, hi]
    return bounds


def apply_fa_ldp(frame, numeric_columns, epsilon, bounds, seed):
    rng = np.random.default_rng(seed)
    out = frame.copy(deep=True)

    # Bounded Laplace mechanism. Missing values stay missing.
    for col in numeric_columns:
        lo, hi = bounds[col]
        original = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        missing = ~np.isfinite(original)
        sentinel = np.zeros(len(original), dtype=bool)
        if col == "md_last_status_age_days":
            sentinel = original == -1
        valid = ~(missing | sentinel)
        clipped = np.clip(original[valid], lo, hi)
        scale = (hi - lo) / epsilon
        noisy = np.clip(clipped + rng.laplace(0.0, scale, size=valid.sum()), lo, hi)
        transformed = original.copy()
        transformed[valid] = noisy
        out[col] = transformed

    # Binary randomized response on a fixed public domain, not split-derived.
    # P(report true value) = exp(eps)/(exp(eps)+1), computed stably.
    keep_probability = 1.0 / (1.0 + np.exp(-epsilon))
    for col in BINARY_COLUMNS:
        values = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        nonmissing = np.isfinite(values)
        if not np.isin(values[nonmissing], [0.0, 1.0]).all():
            raise ValueError(f"{col} is not binary 0/1")
        flip = rng.random(len(values)) >= keep_probability
        transformed = values.copy()
        transformed[nonmissing & flip] = 1.0 - transformed[nonmissing & flip]
        out[col] = transformed

    return out


def utility_report(original, protected, features):
    rows = []
    for col in features:
        a = pd.to_numeric(original[col], errors="coerce").to_numpy(float)
        b = pd.to_numeric(protected[col], errors="coerce").to_numpy(float)
        valid = np.isfinite(a) & np.isfinite(b)
        if not valid.any():
            continue
        av, bv = a[valid], b[valid]
        rmse = float(np.sqrt(np.mean((av - bv) ** 2)))
        scale = float(np.max(av) - np.min(av))
        nrmse = rmse / scale if scale > 0 else 0.0
        corr = float(np.corrcoef(av, bv)[0, 1]) if len(av) > 1 and np.std(av) > 0 and np.std(bv) > 0 else None
        rows.append({
            "feature": col,
            "rmse": rmse,
            "nrmse": nrmse,
            "correlation": corr,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilons", type=float, nargs="+", default=EPSILONS)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input dataset not found: {args.input}")

    data = pd.read_csv(args.input)
    required = set(IDENTIFIERS + BINARY_COLUMNS)
    missing = sorted(required - set(data.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    if set(data["split"].dropna().unique()) != {"train", "validation", "test"}:
        raise SystemExit("Expected train, validation and test splits")
    if data["pair_id"].duplicated().any():
        print("WARNING: pair_id is not unique; inspect before interpreting results.")

    features = [c for c in data.columns if c not in IDENTIFIERS]
    numeric_columns = [
        c for c in features
        if c not in BINARY_COLUMNS and pd.api.types.is_numeric_dtype(data[c])
    ]
    if len(numeric_columns) != 29 or len(BINARY_COLUMNS) != 8:
        raise SystemExit(
            f"Expected 29 numeric + 8 binary features; found "
            f"{len(numeric_columns)} numeric + {len(BINARY_COLUMNS)} binary."
        )

    args.output.mkdir(parents=True, exist_ok=True)
    train = data[data["split"] == "train"]
    bounds = fit_train_bounds(train, numeric_columns)
    (args.output / "train_only_numeric_bounds.json").write_text(
        json.dumps(bounds, indent=2)
    )

    all_rows = []
    utility_rows = []
    model_names = ["catboost", "logistic_regression", "random_forest"]

    # Original-data reference run, retrained in this script for a fair comparison.
    for model_name in model_names:
        all_rows.extend(fit_evaluate(
            data, features, model_name, args.seed, args.output, "original_baseline"
        ))

    for epsilon in args.epsilons:
        if epsilon <= 0:
            raise SystemExit("All epsilon values must be positive.")
        run_name = f"fa_ldp_eps_{epsilon:g}"
        protected = apply_fa_ldp(
            data, numeric_columns, epsilon, bounds,
            seed=args.seed + int(round(epsilon * 10000)),
        )
        protected_dir = args.output / run_name
        protected_dir.mkdir(parents=True, exist_ok=True)
        protected_path = protected_dir / "metadata_v2_protected.csv"
        protected.to_csv(protected_path, index=False)

        total_epsilon = len(numeric_columns) * epsilon + len(BINARY_COLUMNS) * epsilon
        accounting = {
            "mechanism": "bounded Laplace for numeric; binary randomized response",
            "epsilon_per_numeric_feature": epsilon,
            "epsilon_per_binary_feature": epsilon,
            "numeric_feature_count": len(numeric_columns),
            "binary_feature_count": len(BINARY_COLUMNS),
            "basic_sequential_composition_epsilon_per_pair_row": total_epsilon,
            "privacy_unit_scope": "one metadata pair-row feature vector; not user-level",
            "bounds_source": "training split only",
            "caveat": (
                "Experimental accounting only. Train-derived bounds and retained "
                "identifiers/labels require a separate release/threat-model review; "
                "do not claim certified end-to-end DP."
            ),
        }
        (protected_dir / "privacy_accounting.json").write_text(
            json.dumps(accounting, indent=2)
        )

        for model_name in model_names:
            all_rows.extend(fit_evaluate(
                protected, features, model_name, args.seed,
                args.output, run_name
            ))

        for item in utility_report(data, protected, features):
            utility_rows.append({
                "run": run_name,
                "epsilon_per_feature": epsilon,
                **item,
            })

        print(
            f"{run_name}: saved {protected_path}; "
            f"basic composed epsilon={total_epsilon:g}"
        )

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(args.output / "attacker_comparison.csv", index=False)
    (args.output / "attacker_comparison.json").write_text(
        json.dumps(all_rows, indent=2)
    )
    pd.DataFrame(utility_rows).to_csv(
        args.output / "feature_utility.csv", index=False
    )

    print("\nResults:")
    print(metrics_df.to_string(index=False))
    print(f"\nAll outputs: {args.output}")


if __name__ == "__main__":
    main()
