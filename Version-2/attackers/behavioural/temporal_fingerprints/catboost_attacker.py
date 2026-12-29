
import json
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from attackers.common import ROOT


PAIR_PATH = (
    ROOT
    / "data/behavioural/temporal_fingerprints/processed/pairs/"
    / "temporal_pair_features.parquet"
)

MODEL_DIR = (
    ROOT / "results/models/temporal_fingerprints/catboost"
)

RESULT_DIR = (
    ROOT / "results/attackers/temporal_fingerprints/catboost"
)

SEED = 42
CATEGORICAL_FEATURES = ["platform_pair"]

PLATFORM_PAIRS = [
    "instagram__telegram",
    "instagram__twitter",
    "telegram__twitter",
]


def expected_retrieval_metrics(
    frame,
    query_column,
    candidate_column,
    score_column,
    higher_is_better=True,
):
    """
    Calculate retrieval metrics with expected treatment of tied scores.

    The current dataset has at most one relevant candidate per query
    within a platform pair.
    """

    query_results = []

    for query_id, group in frame.groupby(query_column):

        positive = group[group["label"] == 1]

        if positive.empty:
            continue

        if len(positive) != 1:
            raise ValueError(
                f"Expected one positive for query {query_id}; "
                f"found {len(positive)}."
            )

        positive_score = float(
            positive[score_column].iloc[0]
        )

        if higher_is_better:
            better = group[score_column] > positive_score
        else:
            better = group[score_column] < positive_score

        tied = group[score_column] == positive_score

        better_count = int(better.sum())
        tie_count = int(tied.sum())

        first_rank = better_count + 1
        last_rank = better_count + tie_count

        expected_mrr = float(
            np.sum(
                1.0 / np.arange(first_rank, last_rank + 1)
            ) / tie_count
        )

        expected_p1 = (
            1.0 / tie_count
            if first_rank == 1
            else 0.0
        )

        query_results.append({
            "query_profile": int(query_id),
            "precision_at_1": expected_p1,
            "average_precision": expected_mrr,
            "reciprocal_rank": expected_mrr,
            "positive_rank_best": first_rank,
            "positive_rank_worst": last_rank,
            "positive_tie_size": tie_count,
            "candidate_count": int(len(group)),
        })

    if not query_results:
        return {
            "queries_evaluated": 0,
            "precision_at_1": None,
            "map": None,
            "mrr": None,
        }

    result = pd.DataFrame(query_results)

    return {
        "queries_evaluated": int(len(result)),
        "precision_at_1": float(
            result["precision_at_1"].mean()
        ),
        "map": float(
            result["average_precision"].mean()
        ),
        "mrr": float(
            result["reciprocal_rank"].mean()
        ),
    }


def evaluate_retrieval(frame, score_column, higher_is_better):
    """
    Evaluate each platform pair in both retrieval directions.
    """

    results = {}

    for pair_name in PLATFORM_PAIRS:

        pair_frame = frame[
            frame["platform_pair"] == pair_name
        ]

        if pair_frame.empty:
            continue

        profile_a = expected_retrieval_metrics(
            pair_frame,
            query_column="profile_a",
            candidate_column="profile_b",
            score_column=score_column,
            higher_is_better=higher_is_better,
        )

        profile_b = expected_retrieval_metrics(
            pair_frame,
            query_column="profile_b",
            candidate_column="profile_a",
            score_column=score_column,
            higher_is_better=higher_is_better,
        )

        results[pair_name] = {
            "candidate_pairs": int(len(pair_frame)),
            "positive_pairs": int(pair_frame["label"].sum()),
            "a_to_b": profile_a,
            "b_to_a": profile_b,
        }

    return results


def evaluate_binary(frame):
    y_true = frame["label"].to_numpy(dtype=np.int32)
    scores = frame["prediction"].to_numpy(dtype=np.float64)

    if len(np.unique(y_true)) != 2:
        return {}

    predictions = (scores >= 0.5).astype(np.int32)

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_at_threshold_0_5": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall_at_threshold_0_5": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1_at_threshold_0_5": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def get_feature_columns(include_ks):
    columns = []

    for prefix in ["a_f", "b_f", "abs_f", "prod_f"]:
        columns.extend(
            [f"{prefix}{i:02d}" for i in range(35)]
        )

    columns.append("platform_pair")

    if include_ks:
        columns.append("ks_statistic")

    return columns


def validate_pair_dataset(frame):
    required = {
        "profile_a",
        "profile_b",
        "platform_pair",
        "split",
        "label",
        "ks_statistic",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if frame["label"].isna().any():
        raise ValueError("Missing labels.")

    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary.")

    if not set(frame["split"].unique()).issubset(
        {"train", "validation", "test"}
    ):
        raise ValueError("Unexpected split values.")

    if frame.duplicated(
        ["profile_a", "profile_b", "platform_pair", "split"]
    ).any():
        raise ValueError("Duplicate candidate pairs.")

    split_identities = {}

    # Identity-disjointness check using profile metadata is
    # already enforced by pair construction. Here we independently
    # verify profile IDs do not cross partitions.
    for split_name, group in frame.groupby("split"):
        split_identities[split_name] = (
            set(group["profile_a"])
            | set(group["profile_b"])
        )

    names = list(split_identities)

    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = (
                split_identities[first]
                & split_identities[second]
            )

            if overlap:
                raise AssertionError(
                    f"Profile leakage between {first} and {second}."
                )


def train_model(frame, model_name, include_ks):
    """
    Train one CatBoost model and evaluate on validation and test.
    """

    feature_columns = get_feature_columns(include_ks)

    for column in feature_columns:
        if column not in frame.columns:
            raise ValueError(f"Missing model feature: {column}")

    train = frame[frame["split"] == "train"].copy()
    validation = frame[
        frame["split"] == "validation"
    ].copy()
    test = frame[frame["split"] == "test"].copy()

    if train["label"].nunique() != 2:
        raise ValueError("Training partition needs both classes.")

    if validation["label"].nunique() != 2:
        raise ValueError("Validation partition needs both classes.")

    if test["label"].nunique() != 2:
        raise ValueError("Test partition needs both classes.")

    X_train = train[feature_columns].copy()
    X_validation = validation[feature_columns].copy()

    y_train = train["label"].astype(int)
    y_validation = validation["label"].astype(int)

    numeric_columns = [
        column
        for column in feature_columns
        if column not in CATEGORICAL_FEATURES
    ]

    for subset_name, subset in [
        ("train", X_train),
        ("validation", X_validation),
    ]:
        if not np.isfinite(
            subset[numeric_columns].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                f"Non-finite model features in {subset_name}."
            )

    model = CatBoostClassifier(
        iterations=1000,
        depth=5,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        l2_leaf_reg=5.0,
        auto_class_weights="Balanced",
        random_seed=SEED,
        random_strength=1.0,
        verbose=100,
        od_type="Iter",
        od_wait=100,
        allow_writing_files=False,
        thread_count=-1,
    )

    print(f"\n========== TRAINING {model_name} ==========")
    print("Training candidates:", len(train))
    print("Training positives:", int(y_train.sum()))
    print("Validation candidates:", len(validation))
    print("Validation positives:", int(y_validation.sum()))
    print("Features:", len(feature_columns))

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=100,
        use_best_model=True,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{model_name}.cbm"
    model.save_model(str(model_path))

    metrics = {
        "model": model_name,
        "features": feature_columns,
        "best_iteration": int(model.best_iteration_),
        "tree_count": int(model.tree_count_),
        "training_candidates": int(len(train)),
        "training_positives": int(y_train.sum()),
        "validation_candidates": int(len(validation)),
        "validation_positives": int(y_validation.sum()),
        "test_candidates": int(len(test)),
        "test_positives": int(test["label"].sum()),
    }

    for split_name, subset in [
        ("validation", validation),
        ("test", test),
    ]:

        X_subset = subset[feature_columns].copy()

        scores = model.predict_proba(X_subset)[:, 1]

        predictions = subset[
            [
                "profile_a",
                "profile_b",
                "platform_pair",
                "split",
                "label",
                "ks_statistic",
            ]
        ].copy()

        predictions["prediction"] = scores

        predictions.to_parquet(
            RESULT_DIR / f"{model_name}_{split_name}.parquet",
            index=False,
        )

        metrics[split_name] = {
            "binary": evaluate_binary(predictions),
            "retrieval": evaluate_retrieval(
                predictions,
                score_column="prediction",
                higher_is_better=True,
            ),
            "ks_retrieval": evaluate_retrieval(
                predictions,
                score_column="ks_statistic",
                higher_is_better=False,
            ),
        }

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.get_feature_importance(),
    }).sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        RESULT_DIR / f"{model_name}_feature_importance.csv",
        index=False,
    )

    with (
        RESULT_DIR / f"{model_name}_metrics.json"
    ).open("w") as f:
        json.dump(metrics, f, indent=2)

    print("\nBest iteration:", model.best_iteration_)
    print("Saved model:", model_path)

    print("\nTEST RETRIEVAL")

    for pair_name, result in metrics["test"]["retrieval"].items():
        print(f"\n{pair_name}")
        print("A -> B:", result["a_to_b"])
        print("B -> A:", result["b_to_a"])

    print("\nTEST BINARY METRICS")
    print(metrics["test"]["binary"])

    return metrics


def run_catboost_attacker():
    if not PAIR_PATH.exists():
        raise FileNotFoundError(PAIR_PATH)

    frame = pd.read_parquet(PAIR_PATH)

    validate_pair_dataset(frame)

    print("Loaded pair dataset:", len(frame))

    results = {}

    results["catboost_profile_features"] = train_model(
        frame,
        model_name="catboost_profile_features",
        include_ks=False,
    )

    results["catboost_profile_features_ks"] = train_model(
        frame,
        model_name="catboost_profile_features_ks",
        include_ks=True,
    )

    summary_path = RESULT_DIR / "comparison_summary.json"

    with summary_path.open("w") as f:
        json.dump(results, f, indent=2)

    print("\n========== CATBOOST EXPERIMENT COMPLETE ==========")
    print("Comparison:", summary_path)

    return results


if __name__ == "__main__":
    run_catboost_attacker()
