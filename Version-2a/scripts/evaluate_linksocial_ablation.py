#!/usr/bin/env python3
"""
LINKSOCIAL feature ablation: Logistic Regression and CatBoost.

Run from Version-2:
    python scripts/evaluate_linksocial_ablation.py

Reads:
    data/cross_platform/linksocial/pair_features.parquet

Writes only under:
    results/attackers/linksocial/ablation/
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cross_platform/linksocial/pair_features.parquet"
OUT = ROOT / "results/attackers/linksocial/ablation"
MODEL_OUT = OUT / "models"
PREDICTION_OUT = OUT / "predictions"

SEED = 42
SPLITS = ("train", "validation", "test")

# Feature sets are deliberately explicit. G measures the incremental value
# of bigram evidence on top of username + full-name features.
EXPERIMENTS = {
    "A_username_only": ["username"],
    "B_full_name_only": ["full_name"],
    "C_username_full_name": ["username", "full_name"],
    "D_bio_only": ["bio"],
    "E_external_url_only": ["external_url"],
    "F_bigrams_only": ["bigrams"],
    "G_username_full_name_bigrams": ["username", "full_name", "bigrams"],
    "H_all_without_bigrams": [
        "username", "full_name", "bio", "external_url", "location", "picture"
    ],
    "I_all_features": [
        "username", "full_name", "bio", "external_url",
        "bigrams", "location", "picture"
    ],
}

PREFIXES = {
    "username": "username_",
    "full_name": "full_name_",
    "bio": "bio_",
    "external_url": "external_url_",
    "bigrams": "bigrams_",
    "location": "location_",
    "picture": "picture_",
}

META_COLUMNS = {
    "pair_id", "split", "platform_pair", "identity_a", "identity_b",
    "profile_a", "profile_b", "label", "negative_type",
}


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select the F1-maximizing threshold on validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best_index = int(np.nanargmax(f1_values))
    return float(thresholds[best_index])


def calculate_metrics(y_true, scores, threshold) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)

    result = {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positive_count": int((y_true == 1).sum()),
        "negative_count": int((y_true == 0).sum()),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["pr_auc_average_precision"] = float(
            average_precision_score(y_true, scores)
        )
    else:
        result["roc_auc"] = None
        result["pr_auc_average_precision"] = None
    return result


def resolve_features(frame: pd.DataFrame) -> dict[str, list[str]]:
    numeric = set(
        frame.select_dtypes(include=[np.number]).columns
    )
    resolved = {}
    for experiment, groups in EXPERIMENTS.items():
        columns = []
        for group in groups:
            prefix = PREFIXES[group]
            columns.extend(sorted(c for c in numeric if c.startswith(prefix)))
        columns = list(dict.fromkeys(columns))
        if not columns:
            raise ValueError(f"No numeric features resolved for {experiment}")
        resolved[experiment] = columns
    return resolved


def build_lr():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=SEED,
        )),
    ])


def build_catboost():
    return CatBoostClassifier(
        iterations=1000,
        depth=6,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=SEED,
        allow_writing_files=False,
        verbose=False,
        thread_count=4,
    )


def subgroup_rows(
    experiment: str,
    model_name: str,
    test_frame: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> list[dict]:
    rows = []
    working = test_frame.reset_index(drop=True).copy()
    working["score"] = scores
    working["prediction"] = (scores >= threshold).astype(int)

    for pair, group in working.groupby("platform_pair", sort=True):
        values = calculate_metrics(
            group["label"].to_numpy(),
            group["score"].to_numpy(),
            threshold,
        )
        rows.append({
            "experiment": experiment,
            "model": model_name,
            "scope": "platform_pair",
            "subgroup": pair,
            **values,
        })

    negatives = working[working["label"] == 0]
    for negative_type, group in negatives.groupby("negative_type", sort=True):
        false_positive_rate = float(group["prediction"].mean()) if len(group) else 0.0
        rows.append({
            "experiment": experiment,
            "model": model_name,
            "scope": "negative_type",
            "subgroup": negative_type,
            "n": int(len(group)),
            "false_positive_rate": false_positive_rate,
            "mean_score": float(group["score"].mean()) if len(group) else None,
            "threshold": float(threshold),
        })
    return rows


def main():
    if not DATA.is_file():
        raise FileNotFoundError(
            f"Prepared LINKSOCIAL data not found: {DATA}\n"
            "Run scripts/prepare_linksocial.py first."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    PREDICTION_OUT.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(DATA)
    required_metadata = META_COLUMNS
    missing_metadata = required_metadata - set(frame.columns)
    if missing_metadata:
        raise ValueError(f"Missing metadata columns: {sorted(missing_metadata)}")

    if set(frame["split"].unique()) != set(SPLITS):
        raise ValueError(f"Expected splits {SPLITS}; got {sorted(frame['split'].unique())}")

    feature_sets = resolve_features(frame)
    train = frame[frame["split"] == "train"].reset_index(drop=True)
    validation = frame[frame["split"] == "validation"].reset_index(drop=True)
    test = frame[frame["split"] == "test"].reset_index(drop=True)

    if any(part.empty for part in (train, validation, test)):
        raise ValueError("One or more data partitions are empty")

    # Basic split and label checks before any model fitting.
    if train["label"].nunique() != 2 or validation["label"].nunique() != 2:
        raise ValueError("Train and validation must each contain both classes")
    if test["label"].nunique() != 2:
        raise ValueError("Test must contain both classes")

    print("LINKSOCIAL feature ablation")
    print("Rows:", len(frame))
    print("Partitions:", {
        split: int((frame["split"] == split).sum()) for split in SPLITS
    })
    print("Experiments:", len(feature_sets))
    print("Models per experiment: Logistic Regression, CatBoost")
    print("Total fits:", len(feature_sets) * 2)
    print()

    all_summary = []
    all_breakdowns = []
    all_feature_manifest = {}

    y_train = train["label"].to_numpy(dtype=int)
    y_validation = validation["label"].to_numpy(dtype=int)

    for experiment, columns in feature_sets.items():
        all_feature_manifest[experiment] = columns
        print(f"\n===== {experiment} ({len(columns)} features) =====")
        x_train = train[columns].replace([np.inf, -np.inf], np.nan)
        x_validation = validation[columns].replace([np.inf, -np.inf], np.nan)
        x_test = test[columns].replace([np.inf, -np.inf], np.nan)

        for model_name in ("logistic_regression", "catboost"):
            started = time.time()

            if model_name == "logistic_regression":
                model = build_lr()
                model.fit(x_train, y_train)
            else:
                model = build_catboost()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(
                        x_train,
                        y_train,
                        eval_set=(x_validation, y_validation),
                        early_stopping_rounds=80,
                        verbose=False,
                    )

            validation_scores = model.predict_proba(x_validation)[:, 1]
            test_scores = model.predict_proba(x_test)[:, 1]
            threshold = select_threshold(y_validation, validation_scores)

            validation_metrics = calculate_metrics(
                y_validation, validation_scores, threshold
            )
            test_metrics = calculate_metrics(
                test["label"].to_numpy(dtype=int), test_scores, threshold
            )

            elapsed = time.time() - started
            row = {
                "experiment": experiment,
                "model": model_name,
                "feature_count": len(columns),
                "features": ", ".join(columns),
                "fit_seconds": round(elapsed, 2),
                "best_iteration": (
                    int(model.get_best_iteration())
                    if model_name == "catboost" else None
                ),
                "validation": validation_metrics,
                "test": test_metrics,
            }
            all_summary.append(row)

            safe_name = f"{experiment}__{model_name}"
            joblib.dump(model, MODEL_OUT / f"{safe_name}.joblib")

            # Persist test predictions for later error analysis.
            prediction = test[
                ["pair_id", "platform_pair", "identity_a", "identity_b",
                 "label", "negative_type"]
            ].copy().reset_index(drop=True)
            prediction["score"] = test_scores
            prediction["prediction"] = (test_scores >= threshold).astype(int)
            prediction.to_parquet(
                PREDICTION_OUT / f"{safe_name}_test.parquet",
                index=False,
            )

            # Keep validation predictions too, so threshold selection is auditable.
            val_prediction = validation[
                ["pair_id", "platform_pair", "identity_a", "identity_b",
                 "label", "negative_type"]
            ].copy().reset_index(drop=True)
            val_prediction["score"] = validation_scores
            val_prediction["prediction"] = (
                validation_scores >= threshold
            ).astype(int)
            val_prediction.to_parquet(
                PREDICTION_OUT / f"{safe_name}_validation.parquet",
                index=False,
            )

            all_breakdowns.extend(subgroup_rows(
                experiment, model_name, test, test_scores, threshold
            ))

            print(
                f"{model_name:22s} "
                f"val_F1={validation_metrics['f1']:.4f} "
                f"test_F1={test_metrics['f1']:.4f} "
                f"test_ROC-AUC={test_metrics['roc_auc']:.4f} "
                f"test_PR-AUC={test_metrics['pr_auc_average_precision']:.4f} "
                f"({elapsed:.1f}s)"
            )

    # Flatten nested validation/test metrics into analysis-friendly columns.
    flat_rows = []
    for row in all_summary:
        flat = {
            k: v for k, v in row.items()
            if k not in ("validation", "test")
        }
        for split_name in ("validation", "test"):
            for metric, value in row[split_name].items():
                flat[f"{split_name}_{metric}"] = value
        flat_rows.append(flat)

    summary_df = pd.DataFrame(flat_rows)
    summary_df.to_csv(OUT / "ablation_summary.csv", index=False)
    pd.DataFrame(all_breakdowns).to_csv(
        OUT / "ablation_test_breakdown.csv", index=False
    )

    report = {
        "source": str(DATA.relative_to(ROOT)),
        "seed": SEED,
        "threshold_selection": "F1-maximizing threshold selected on validation split",
        "models": ["Logistic Regression", "CatBoost"],
        "experiments": EXPERIMENTS,
        "resolved_feature_columns": all_feature_manifest,
        "results": all_summary,
        "notes": [
            "All experiments use the same identity-level train/validation/test partitions.",
            "No identity, pair ID, split, platform-pair, profile path, label, or negative-type metadata is used as a model feature.",
            "CatBoost uses validation early stopping; test data is not used for fitting or threshold selection.",
            "G compares username + full name + bigrams against C to estimate the incremental value of bigrams.",
            "Subgroup metrics use the single global validation-selected threshold for that model/feature set.",
        ],
    }
    (OUT / "ablation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\n===== TOP CONFIGURATIONS BY TEST F1 =====")
    print(
        summary_df.sort_values("test_f1", ascending=False)[
            ["experiment", "model", "feature_count", "test_f1",
             "test_roc_auc", "test_pr_auc_average_precision"]
        ].head(12).to_string(index=False)
    )
    print("\nSaved:")
    print(" ", OUT / "ablation_summary.csv")
    print(" ", OUT / "ablation_test_breakdown.csv")
    print(" ", OUT / "ablation_report.json")
    print(" ", MODEL_OUT)
    print(" ", PREDICTION_OUT)


if __name__ == "__main__":
    main()
