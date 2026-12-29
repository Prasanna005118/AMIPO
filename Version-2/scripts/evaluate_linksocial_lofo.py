#!/usr/bin/env python3
"""
Leave-one-feature-group-out (LOFO) evaluation for the LINKSOCIAL benchmark.

Starts from the complete 38-feature set and removes exactly one feature group
per experiment. It reuses the existing identity-disjoint train/validation/test
split and never modifies the prepared dataset or earlier experiment outputs.

Run from the Version-2 project root:
    python scripts/evaluate_linksocial_lofo.py

Outputs:
    results/attackers/linksocial/lofo/
        lofo_summary.csv
        lofo_test_breakdown.csv
        lofo_report.json
        models/
        predictions/
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cross_platform" / "linksocial"
OUT_DIR = ROOT / "results" / "attackers" / "linksocial" / "lofo"
MODEL_DIR = OUT_DIR / "models"
PRED_DIR = OUT_DIR / "predictions"

DATA_FILE = DATA_DIR / "pair_features.parquet"
SEED = 42
MAX_ITER = 1200
EARLY_STOPPING_ROUNDS = 100

# Feature groups are detected by their stable prefixes. This avoids assuming
# particular suffixes for presence/equality features while still checking the
# expected group sizes from the 38-feature LINKSOCIAL preparation.
EXPECTED_GROUP_SIZES = {
    "username": 6,
    "full_name": 6,
    "bio": 6,
    "external_url": 7,
    "bigrams": 4,
    "location": 6,
    "picture": 3,
}

def detect_feature_groups(columns):
    groups = {}
    for group_name, expected_size in EXPECTED_GROUP_SIZES.items():
        prefix = group_name + "_"
        members = [column for column in columns if column.startswith(prefix)]
        if len(members) != expected_size:
            raise ValueError(
                f"Feature group '{group_name}' expected {expected_size} columns "
                f"with prefix '{prefix}', found {len(members)}: {members}"
            )
        groups[group_name] = sorted(members)
    return groups


def metric_dict(y_true, scores, predictions):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc_average_precision": float(average_precision_score(y_true, scores)),
    }


def choose_f1_threshold(y_true, scores):
    # Evaluate thresholds at observed validation scores. Include endpoints so
    # the search remains well-defined even for unusual score distributions.
    candidates = np.unique(np.concatenate(([0.0], scores, [1.0])))
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        value = f1_score(y_true, pred, zero_division=0)
        if value > best_f1:
            best_threshold, best_f1 = float(threshold), float(value)
    return best_threshold, float(best_f1)


def build_models():
    lr = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=SEED,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    cat = CatBoostClassifier(
        iterations=MAX_ITER,
        depth=6,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=SEED,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    return {"logistic_regression": lr, "catboost": cat}


def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    raw = model.decision_function(X)
    # LogisticRegression pipeline has predict_proba; this is a safe fallback.
    return raw


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Could not find prepared data: {DATA_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_FILE)
    required = {"split", "label", "platform_pair"}
    missing_required = required - set(df.columns)
    if missing_required:
        raise ValueError(f"Missing required columns: {sorted(missing_required)}")

    feature_groups = detect_feature_groups(df.columns)
    all_features = [f for group in feature_groups.values() for f in group]
    if len(all_features) != 38 or len(set(all_features)) != 38:
        raise AssertionError(
            f"Expected 38 unique grouped features, found {len(all_features)}"
        )

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "validation"].copy()
    test = df[df["split"] == "test"].copy()
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("One or more train/validation/test splits are empty.")

    y_train = train["label"].astype(int).to_numpy()
    y_val = val["label"].astype(int).to_numpy()
    y_test = test["label"].astype(int).to_numpy()

    experiments = [("all_features", all_features)]
    for group_name, group_features in feature_groups.items():
        remaining = [f for f in all_features if f not in group_features]
        experiments.append((f"without_{group_name}", remaining))

    print("LINKSOCIAL leave-one-feature-group-out evaluation")
    print(f"Rows: {len(df):,} | Full feature count: {len(all_features)}")
    print(
        f"Splits: train={len(train):,}, validation={len(val):,}, "
        f"test={len(test):,}"
    )
    print("Models: Logistic Regression, CatBoost")
    print("Threshold: F1-maximizing threshold selected on validation only")
    print(f"Output: {OUT_DIR}")

    summary_rows = []
    breakdown_rows = []
    report = {
        "experiment": "LINKSOCIAL leave-one-feature-group-out",
        "seed": SEED,
        "feature_groups": feature_groups,
        "full_feature_count": len(all_features),
        "split_sizes": {
            "train": int(len(train)),
            "validation": int(len(val)),
            "test": int(len(test)),
        },
        "threshold_selection": "F1-maximizing threshold on validation split only",
        "experiments": {},
    }

    for experiment_name, features in experiments:
        print(f"\n===== {experiment_name} ({len(features)} features) =====")
        report["experiments"][experiment_name] = {
            "features": features,
            "feature_count": len(features),
            "models": {},
        }

        X_train = train[features].astype(float)
        X_val = val[features].astype(float)
        X_test = test[features].astype(float)

        for model_name, model in build_models().items():
            if model_name == "catboost":
                model.fit(
                    X_train,
                    y_train,
                    eval_set=(X_val, y_val),
                    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                    verbose=False,
                )
            else:
                model.fit(X_train, y_train)

            val_scores = get_scores(model, X_val)
            test_scores = get_scores(model, X_test)
            threshold, val_best_f1 = choose_f1_threshold(y_val, val_scores)
            val_predictions = (val_scores >= threshold).astype(int)
            test_predictions = (test_scores >= threshold).astype(int)

            val_metrics = metric_dict(y_val, val_scores, val_predictions)
            test_metrics = metric_dict(y_test, test_scores, test_predictions)

            summary_rows.append(
                {
                    "experiment": experiment_name,
                    "removed_group": (
                        experiment_name.removeprefix("without_")
                        if experiment_name.startswith("without_")
                        else "none"
                    ),
                    "model": model_name,
                    "feature_count": len(features),
                    "threshold": threshold,
                    "validation_best_f1": val_best_f1,
                    **{f"validation_{k}": v for k, v in val_metrics.items()},
                    **{f"test_{k}": v for k, v in test_metrics.items()},
                }
            )

            pred_frame = test[
                [c for c in ["pair_id", "platform_pair", "negative_type", "label"] if c in test]
            ].copy()
            pred_frame["score"] = test_scores
            pred_frame["prediction"] = test_predictions
            pred_path = PRED_DIR / f"{experiment_name}__{model_name}.parquet"
            pred_frame.to_parquet(pred_path, index=False)

            model_path = MODEL_DIR / f"{experiment_name}__{model_name}"
            if model_name == "catboost":
                model.save_model(str(model_path) + ".cbm")
            else:
                import joblib
                joblib.dump(model, str(model_path) + ".joblib")

            model_report = {
                "threshold": threshold,
                "validation_best_f1": val_best_f1,
                "validation": val_metrics,
                "test": test_metrics,
                "prediction_file": str(pred_path.relative_to(ROOT)),
                "model_file": str((Path(str(model_path) + (".cbm" if model_name == "catboost" else ".joblib"))).relative_to(ROOT)),
            }
            report["experiments"][experiment_name]["models"][model_name] = model_report

            print(
                f"{model_name:20s} "
                f"val_F1={val_metrics['f1']:.4f} "
                f"test_F1={test_metrics['f1']:.4f} "
                f"test_ROC={test_metrics['roc_auc']:.4f} "
                f"test_PR={test_metrics['pr_auc_average_precision']:.4f}"
            )

            # Per-platform-pair and negative-type diagnostics on the held-out test set.
            for pair_name, group in pred_frame.groupby("platform_pair"):
                idx = group.index
                local_y = group["label"].astype(int).to_numpy()
                local_scores = group["score"].to_numpy()
                local_pred = group["prediction"].to_numpy()
                row = {
                    "experiment": experiment_name,
                    "model": model_name,
                    "platform_pair": pair_name,
                    "n": int(len(group)),
                    **metric_dict(local_y, local_scores, local_pred),
                }
                breakdown_rows.append(row)

            if "negative_type" in pred_frame.columns:
                negatives = pred_frame[pred_frame["label"] == 0]
                for negative_type, group in negatives.groupby("negative_type"):
                    breakdown_rows.append(
                        {
                            "experiment": experiment_name,
                            "model": model_name,
                            "platform_pair": "ALL",
                            "negative_type": negative_type,
                            "n": int(len(group)),
                            "false_positive_rate": float(group["prediction"].mean()),
                            "mean_score": float(group["score"].mean()),
                        }
                    )

    summary = pd.DataFrame(summary_rows)
    # Delta is measured against the full-feature baseline for the same model.
    for model_name in summary["model"].unique():
        baseline = summary[
            (summary["experiment"] == "all_features")
            & (summary["model"] == model_name)
        ].iloc[0]
        mask = summary["model"] == model_name
        summary.loc[mask, "test_f1_delta_vs_full"] = (
            summary.loc[mask, "test_f1"] - baseline["test_f1"]
        )
        summary.loc[mask, "test_roc_auc_delta_vs_full"] = (
            summary.loc[mask, "test_roc_auc"] - baseline["test_roc_auc"]
        )
        summary.loc[mask, "test_pr_auc_delta_vs_full"] = (
            summary.loc[mask, "test_pr_auc_average_precision"]
            - baseline["test_pr_auc_average_precision"]
        )

    summary.to_csv(OUT_DIR / "lofo_summary.csv", index=False)
    pd.DataFrame(breakdown_rows).to_csv(
        OUT_DIR / "lofo_test_breakdown.csv", index=False
    )
    report["summary_file"] = str((OUT_DIR / "lofo_summary.csv").relative_to(ROOT))
    report["breakdown_file"] = str(
        (OUT_DIR / "lofo_test_breakdown.csv").relative_to(ROOT)
    )
    with open(OUT_DIR / "lofo_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n===== LOFO ranking (CatBoost, test F1 drop when group is removed) =====")
    cat_rows = summary[summary["model"] == "catboost"].copy()
    cat_rows["f1_drop"] = -cat_rows["test_f1_delta_vs_full"]
    cat_rows = cat_rows.sort_values("f1_drop", ascending=False)
    for _, row in cat_rows.iterrows():
        print(
            f"{row['experiment']:22s} "
            f"test_F1={row['test_f1']:.4f} "
            f"delta={row['test_f1_delta_vs_full']:+.4f}"
        )

    print(f"\nSummary: {OUT_DIR / 'lofo_summary.csv'}")
    print(f"Breakdown: {OUT_DIR / 'lofo_test_breakdown.csv'}")
    print(f"Report: {OUT_DIR / 'lofo_report.json'}")
    print("Existing LINKSOCIAL and XSiteTraj results were not modified.")


if __name__ == "__main__":
    main()
