
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from attackers.common import ROOT, SEED
from data.unified_loader import load_dataset


MODEL_DIR = ROOT / "results/models/linksocial/pipeline"
RESULT_DIR = ROOT / "results/attackers/linksocial/pipeline"


def select_threshold(y_true, scores):
    """Select the F1-maximizing threshold using validation predictions only."""
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, scores])

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        value = f1_score(y_true, predictions, zero_division=0)

        if value > best_f1:
            best_threshold = float(threshold)
            best_f1 = float(value)

    return best_threshold


def binary_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, scores)
        ),
    }



def ranking_metrics(metadata, scores):
    """
    Evaluate three-candidate identity retrieval.

    Each query is identified by:
        (platform_pair, profile_a)

    Each query must contain exactly three candidates
    and exactly one positive candidate.
    """

    required = {"platform_pair", "profile_a", "label"}
    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Missing ranking metadata columns: {sorted(missing)}"
        )

    if len(metadata) != len(scores):
        raise ValueError(
            "Metadata and prediction score lengths do not match."
        )

    frame = metadata[
        ["platform_pair", "profile_a", "label"]
    ].copy()

    frame["label"] = frame["label"].to_numpy(dtype=int)
    frame["score"] = np.asarray(scores, dtype=float)

    if not np.isfinite(frame["score"]).all():
        raise ValueError("Ranking scores contain non-finite values.")

    def evaluate_groups(part):
        reciprocal_ranks = []

        for _, group in part.groupby(
            ["platform_pair", "profile_a"],
            sort=False,
        ):
            if len(group) != 3:
                raise ValueError(
                    "Ranking group does not contain exactly "
                    f"3 candidates: found {len(group)}."
                )

            if int(group["label"].sum()) != 1:
                raise ValueError(
                    "Ranking group does not contain exactly "
                    "one positive candidate."
                )

            ordered = group.sort_values(
                "score",
                ascending=False,
                kind="mergesort",
            )

            positive_rank = (
                np.flatnonzero(
                    ordered["label"].to_numpy() == 1
                )[0] + 1
            )

            reciprocal_ranks.append(1.0 / positive_rank)

        if not reciprocal_ranks:
            raise ValueError("No ranking groups available.")

        reciprocal_ranks = np.asarray(
            reciprocal_ranks,
            dtype=float,
        )

        return {
            "query_groups": int(len(reciprocal_ranks)),
            "precision_at_1": float(
                np.mean(reciprocal_ranks == 1.0)
            ),
            "map": float(np.mean(reciprocal_ranks)),
        }

    overall = evaluate_groups(frame)

    per_platform_pair = {}

    for platform_pair, part in frame.groupby(
        "platform_pair",
        sort=True,
    ):
        per_platform_pair[platform_pair] = evaluate_groups(part)

    return {
        "overall": overall,
        "per_platform_pair": per_platform_pair,
    }



class LinkSocialCatBoostAttacker:

    def __init__(
        self,
        iterations=1200,
        depth=6,
        learning_rate=0.03,
        early_stopping_rounds=100,
        thread_count=4,
    ):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.thread_count = thread_count

    def run(self):
        print("\nLoading LINKSOCIAL through unified loader...")

        dataset = load_dataset("linksocial")

        train = dataset.train
        validation = dataset.validation
        test = dataset.test

        features = dataset.feature_columns

        if len(features) != 38:
            raise ValueError(
                f"Expected 38 LINKSOCIAL features, got {len(features)}"
            )

        X_train = train.X
        X_validation = validation.X
        X_test = test.X

        y_train = train.y.to_numpy(dtype=int)
        y_validation = validation.y.to_numpy(dtype=int)
        y_test = test.y.to_numpy(dtype=int)

        print("Training CatBoost...")
        print(f"Features: {len(features)}")
        print(f"Train rows: {len(X_train):,}")
        print(f"Validation rows: {len(X_validation):,}")
        print(f"Test rows: {len(X_test):,}")

        model = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
            thread_count=self.thread_count,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_validation, y_validation),
            early_stopping_rounds=self.early_stopping_rounds,
            use_best_model=True,
            verbose=False,
        )

        validation_scores = model.predict_proba(X_validation)[:, 1]
        test_scores = model.predict_proba(X_test)[:, 1]

        threshold = select_threshold(
            y_validation,
            validation_scores,
        )

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)

        model_path = MODEL_DIR / "linksocial_catboost.cbm"
        model.save_model(str(model_path))

        report = {
            "dataset": "LINKSOCIAL",
            "attacker": "cross_platform_catboost",
            "model": "CatBoostClassifier",
            "feature_count": len(features),
            "features": features,
            "threshold": threshold,
            "threshold_selected_on": "validation",
            "best_iteration": int(model.get_best_iteration()),
            "parameters": {
                "iterations": self.iterations,
                "depth": self.depth,
                "learning_rate": self.learning_rate,
                "early_stopping_rounds": self.early_stopping_rounds,
                "auto_class_weights": "Balanced",
                "random_seed": SEED,
            },
        }

        for split_name, split_data, scores in (
            ("validation", validation, validation_scores),
            ("test", test, test_scores),
        ):
            y_true = split_data.y.to_numpy(dtype=int)

            binary = binary_metrics(
                y_true,
                scores,
                threshold,
            )

            ranking = ranking_metrics(
                split_data.metadata,
                scores,
            )

            report[split_name] = {
                "binary": binary,
                "ranking": ranking,
            }

            output = split_data.metadata.copy().reset_index(drop=True)
            output["y_true"] = y_true
            output["score"] = scores
            output["prediction"] = (scores >= threshold).astype(int)

            output.to_parquet(
                RESULT_DIR / f"linksocial_catboost_{split_name}.parquet",
                index=False,
            )

            print(f"\n{split_name.upper()} RESULTS")
            print(
                "Binary:",
                " | ".join(
                    f"{key}={value:.4f}"
                    for key, value in binary.items()
                ),
            )
            print("Ranking:", ranking["overall"])

            for pair, values in ranking["per_platform_pair"].items():
                print(f"  {pair}: {values}")

        importance = pd.DataFrame({
            "feature": features,
            "importance": model.get_feature_importance(),
        }).sort_values("importance", ascending=False)

        importance.to_csv(
            RESULT_DIR / "catboost_feature_importance.csv",
            index=False,
        )

        report_path = RESULT_DIR / "linksocial_catboost_metrics.json"
        report_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\nSaved model:", model_path)
        print("Saved report:", report_path)
        print("LINKSOCIAL CatBoost pipeline completed.")

        return report
