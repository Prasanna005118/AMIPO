#!/usr/bin/env python3
"""
Evaluate DeLink-protected LINKSOCIAL profiles with the existing CatBoost
cross-platform attacker.

Runs four matched experiments:
  1. original LINKSOCIAL profiles (fresh in-script reference baseline)
  2. username-only protected profiles
  3. full_name-only protected profiles
  4. username + full_name protected profiles

Important design choices:
- Reuses the original identity_pairs.parquet. Negative candidates are NOT
  resampled after protection; this keeps the evaluation pairs fixed.
- Reuses original train/validation/test assignments.
- Recomputes all 38 pair features from each profile version using the exact
  pair_features() implementation in scripts/prepare_linksocial.py.
- Retrains the same CatBoost configuration independently for each variant.
- Selects an F1-maximizing threshold on validation only.
- Reports binary metrics and three-candidate retrieval metrics, overall and
  per platform pair.
- Does not overwrite the original attacker model/results.

Run from AMIPO Version-2a:
  python scripts/evaluate_delink.py --root .

Optional:
  --variants original username full_name both
  --thread-count 4
  --iterations 1200
  --depth 6
  --learning-rate 0.03
  --early-stopping-rounds 100
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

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

LOG = logging.getLogger("evaluate_delink")

META_COLUMNS = {
    "pair_id",
    "split",
    "platform_pair",
    "identity_a",
    "identity_b",
    "profile_a",
    "profile_b",
    "label",
    "negative_type",
}

VARIANT_FILES = {
    "original": None,
    "username": "profiles_delink_username.parquet",
    "full_name": "profiles_delink_full_name.parquet",
    "both": "profiles_delink_both.parquet",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Matched CatBoost evaluation of DeLink protection variants."
    )
    parser.add_argument("--root", default=".")
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANT_FILES),
        default=["original", "username", "full_name", "both"],
    )
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    parser.add_argument("--thread-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="results/protectors/delink/evaluation",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Same validation-only F1 threshold selection as linksocial_pipeline.py."""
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


def binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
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
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, scores)
        ),
    }


def ranking_metrics(
    metadata: pd.DataFrame,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Same 3-candidate retrieval evaluation as linksocial_pipeline.py."""
    required = {"platform_pair", "profile_a", "label"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(
            f"Missing ranking metadata columns: {sorted(missing)}"
        )
    if len(metadata) != len(scores):
        raise ValueError("Ranking metadata and score lengths differ.")

    frame = metadata[["platform_pair", "profile_a", "label"]].copy()
    frame["label"] = frame["label"].to_numpy(dtype=int)
    frame["score"] = np.asarray(scores, dtype=float)

    if not np.isfinite(frame["score"]).all():
        raise ValueError("Ranking scores contain non-finite values.")

    def evaluate_groups(part: pd.DataFrame) -> dict[str, float | int]:
        reciprocal_ranks = []

        for _, group in part.groupby(
            ["platform_pair", "profile_a"],
            sort=False,
        ):
            if len(group) != 3:
                raise ValueError(
                    "Ranking group must contain exactly 3 candidates; "
                    f"found {len(group)}."
                )
            if int(group["label"].sum()) != 1:
                raise ValueError(
                    "Ranking group must contain exactly one positive."
                )

            ordered = group.sort_values(
                "score",
                ascending=False,
                kind="mergesort",
            )
            positive_rank = (
                np.flatnonzero(ordered["label"].to_numpy() == 1)[0] + 1
            )
            reciprocal_ranks.append(1.0 / positive_rank)

        if not reciprocal_ranks:
            raise ValueError("No ranking groups available.")

        rr = np.asarray(reciprocal_ranks, dtype=float)
        return {
            "query_groups": int(len(rr)),
            "precision_at_1": float(np.mean(rr == 1.0)),
            "map": float(np.mean(rr)),
        }

    overall = evaluate_groups(frame)
    per_platform_pair = {
        str(pair): evaluate_groups(part)
        for pair, part in frame.groupby("platform_pair", sort=True)
    }
    return {
        "overall": overall,
        "per_platform_pair": per_platform_pair,
    }


def load_and_validate_inputs(root: Path):
    data_dir = root / "data/cross_platform/linksocial"
    profiles_path = data_dir / "profiles.parquet"
    pairs_path = data_dir / "identity_pairs.parquet"
    original_features_path = data_dir / "pair_features.parquet"
    split_path = data_dir / "identity_splits.parquet"

    for path in (profiles_path, pairs_path, original_features_path, split_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Required LINKSOCIAL artifact missing: {path}\n"
                "The evaluator expects the existing prepared dataset; "
                "it will not regenerate or resample it."
            )

    profiles = pd.read_parquet(profiles_path)
    pairs = pd.read_parquet(pairs_path)
    original_features = pd.read_parquet(original_features_path)
    splits = pd.read_parquet(split_path)

    profile_required = {
        "identity_id", "platform", "profile_file", "username", "full_name",
        "bio", "external_url", "bigrams", "location", "picture_url",
    }
    pair_required = META_COLUMNS
    split_required = {"identity_id", "split"}

    for label, frame, required in (
        ("profiles", profiles, profile_required),
        ("identity_pairs", pairs, pair_required),
        ("identity_splits", splits, split_required),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{label} is missing required columns: {sorted(missing)}"
            )

    if profiles["profile_file"].duplicated().any():
        raise ValueError("profile_file is not unique in original profiles.")
    if pairs["pair_id"].duplicated().any():
        raise ValueError("pair_id is not unique in identity_pairs.parquet.")

    # Feature order is inherited from the prepared original feature table.
    feature_columns = [
        col for col in original_features.columns
        if col not in META_COLUMNS
    ]
    if len(feature_columns) != 38:
        raise ValueError(
            f"Expected the established 38 pair features, found "
            f"{len(feature_columns)}."
        )

    # Verify the fixed pair table is exactly the one represented in the
    # original feature table.
    if len(pairs) != len(original_features):
        raise ValueError(
            "identity_pairs and pair_features row counts differ."
        )
    for col in (
        "pair_id", "split", "platform_pair", "identity_a", "identity_b",
        "profile_a", "profile_b", "label", "negative_type",
    ):
        if not pairs[col].reset_index(drop=True).equals(
            original_features[col].reset_index(drop=True)
        ):
            raise ValueError(
                f"Pair metadata mismatch between identity_pairs and "
                f"pair_features in column {col!r}."
            )

    # Identity-disjoint split validation.
    split_sets = {
        name: set(splits.loc[splits["split"] == name, "identity_id"])
        for name in ("train", "validation", "test")
    }
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = split_sets[left] & split_sets[right]
        if overlap:
            raise ValueError(
                f"Identity leakage between {left} and {right}: "
                f"{len(overlap)} identities."
            )

    expected_split = dict(zip(splits.identity_id, splits.split))
    for row in pairs.itertuples(index=False):
        if expected_split.get(row.identity_a) != row.split:
            raise ValueError(
                f"identity_a split mismatch for pair {row.pair_id}"
            )
        if expected_split.get(row.identity_b) != row.split:
            raise ValueError(
                f"identity_b split mismatch for pair {row.pair_id}"
            )

    return profiles, pairs, original_features, feature_columns


def build_variant_pair_features(
    profiles: pd.DataFrame,
    pairs: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Recompute pair features with the exact preparation implementation.
    Only profile text/name data changes; pair membership and splits stay fixed.
    """
    # Import the authoritative feature function instead of maintaining a
    # second copy that could drift from prepare_linksocial.py.
    try:
        from scripts.prepare_linksocial import pair_features
    except Exception as exc:
        raise ImportError(
            "Could not import pair_features from scripts/prepare_linksocial.py. "
            "Run this script from the AMIPO project root."
        ) from exc

    required_profile_fields = {
        "profile_file", "username", "full_name", "bio", "external_url",
        "bigrams", "location", "picture_url",
    }
    missing = required_profile_fields - set(profiles.columns)
    if missing:
        raise ValueError(
            f"Protected profiles missing columns: {sorted(missing)}"
        )

    profile_lookup = {
        str(row["profile_file"]): row
        for row in profiles.to_dict(orient="records")
    }

    feature_rows = []
    for pair in pairs.itertuples(index=False):
        try:
            profile_a = profile_lookup[str(pair.profile_a)]
            profile_b = profile_lookup[str(pair.profile_b)]
        except KeyError as exc:
            raise ValueError(
                f"Pair references profile absent from protected dataset: {exc}"
            ) from exc

        feature_rows.append(pair_features(profile_a, profile_b))

    feature_frame = pd.DataFrame(feature_rows)
    missing_features = set(feature_columns) - set(feature_frame.columns)
    extra_features = set(feature_frame.columns) - set(feature_columns)
    if missing_features or extra_features:
        raise ValueError(
            "Recomputed feature schema differs from original.\n"
            f"Missing: {sorted(missing_features)}\n"
            f"Extra: {sorted(extra_features)}"
        )

    feature_frame = (
        feature_frame[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    metadata = pairs.reset_index(drop=True).copy()
    result = pd.concat([metadata, feature_frame], axis=1)
    if len(result) != len(pairs):
        raise AssertionError("Feature recomputation changed pair count.")
    return result


def load_variant_profiles(
    root: Path,
    original_profiles: pd.DataFrame,
    variant: str,
) -> pd.DataFrame:
    if variant == "original":
        return original_profiles.copy()

    filename = VARIANT_FILES[variant]
    path = root / "results/protectors/delink" / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Protected profiles not found for {variant}: {path}"
        )

    profiles = pd.read_parquet(path)
    if len(profiles) != len(original_profiles):
        raise ValueError(
            f"{variant}: profile count changed "
            f"({len(original_profiles)} -> {len(profiles)})."
        )

    # Protect against row-order or identity/profile mapping drift.
    original_keys = original_profiles[
        ["profile_file", "identity_id", "platform"]
    ].reset_index(drop=True)
    protected_keys = profiles[
        ["profile_file", "identity_id", "platform"]
    ].reset_index(drop=True)
    if not original_keys.equals(protected_keys):
        raise ValueError(
            f"{variant}: profile order/identity mapping differs from original."
        )

    # Ensure the intended fields changed and all non-target profile attributes
    # were preserved. This catches accidental changes to bios, URLs, etc.
    target_fields = {
        "username": {"username"},
        "full_name": {"full_name"},
        "both": {"username", "full_name"},
    }[variant]
    invariant_columns = [
        col for col in original_profiles.columns
        if col not in target_fields and col != "bigrams"
    ]
    for col in invariant_columns:
        left = original_profiles[col].reset_index(drop=True)
        right = profiles[col].reset_index(drop=True)
        if not left.equals(right):
            raise ValueError(
                f"{variant}: unexpected changes detected in column {col!r}."
            )

    return profiles


def train_evaluate_variant(
    variant: str,
    frame: pd.DataFrame,
    feature_columns: list[str],
    output_dir: Path,
    args,
) -> dict[str, Any]:
    train = frame.loc[frame.split == "train"].reset_index(drop=True)
    validation = frame.loc[frame.split == "validation"].reset_index(drop=True)
    test = frame.loc[frame.split == "test"].reset_index(drop=True)

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(f"{variant}: one or more splits are empty.")

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]
    X_test = test[feature_columns]
    y_train = train.label.to_numpy(dtype=int)
    y_validation = validation.label.to_numpy(dtype=int)
    y_test = test.label.to_numpy(dtype=int)

    model = CatBoostClassifier(
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.learning_rate,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=args.seed,
        allow_writing_files=False,
        verbose=False,
        thread_count=args.thread_count,
    )

    LOG.info(
        "%s: fitting CatBoost (%d train / %d validation / %d test rows)",
        variant, len(train), len(validation), len(test),
    )
    model.fit(
        X_train,
        y_train,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=args.early_stopping_rounds,
        use_best_model=True,
        verbose=False,
    )

    validation_scores = model.predict_proba(X_validation)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    threshold = select_threshold(y_validation, validation_scores)

    variant_dir = output_dir / variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    model_path = variant_dir / "catboost.cbm"
    model.save_model(str(model_path))

    report: dict[str, Any] = {
        "variant": variant,
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "threshold": threshold,
        "threshold_selected_on": "validation",
        "best_iteration": int(model.get_best_iteration()),
        "parameters": {
            "iterations": args.iterations,
            "depth": args.depth,
            "learning_rate": args.learning_rate,
            "early_stopping_rounds": args.early_stopping_rounds,
            "auto_class_weights": "Balanced",
            "random_seed": args.seed,
            "thread_count": args.thread_count,
        },
        "split_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
    }

    for split_name, split_frame, scores in (
        ("validation", validation, validation_scores),
        ("test", test, test_scores),
    ):
        y_true = split_frame.label.to_numpy(dtype=int)
        binary = binary_metrics(y_true, scores, threshold)
        ranking = ranking_metrics(split_frame, scores)
        report[split_name] = {
            "binary": binary,
            "ranking": ranking,
        }

        prediction_columns = [
            "pair_id", "platform_pair", "identity_a", "identity_b",
            "profile_a", "profile_b", "label", "negative_type",
        ]
        predictions = split_frame[prediction_columns].copy()
        predictions["score"] = scores
        predictions["prediction"] = (scores >= threshold).astype(int)
        predictions.to_parquet(
            variant_dir / f"{split_name}_predictions.parquet",
            index=False,
        )

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.get_feature_importance(),
    }).sort_values("importance", ascending=False)
    importance.to_csv(variant_dir / "feature_importance.csv", index=False)

    (variant_dir / "metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    test_binary = report["test"]["binary"]
    test_ranking = report["test"]["ranking"]["overall"]
    LOG.info(
        "%s TEST: F1=%.4f ROC-AUC=%.4f PR-AUC=%.4f P@1=%.4f MAP=%.4f",
        variant,
        test_binary["f1"],
        test_binary["roc_auc"],
        test_binary["pr_auc_average_precision"],
        test_ranking["precision_at_1"],
        test_ranking["map"],
    )
    for pair, values in report["test"]["ranking"]["per_platform_pair"].items():
        LOG.info(
            "  %s: P@1=%.4f MAP=%.4f",
            pair,
            values["precision_at_1"],
            values["map"],
        )

    return report


def make_comparison_table(reports: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    baseline = reports.get("original", {}).get("test", {}).get("binary", {})

    for variant, report in reports.items():
        binary = report["test"]["binary"]
        ranking = report["test"]["ranking"]["overall"]
        rows.append({
            "variant": variant,
            "threshold": binary["threshold"],
            "accuracy": binary["accuracy"],
            "balanced_accuracy": binary["balanced_accuracy"],
            "precision": binary["precision"],
            "recall": binary["recall"],
            "f1": binary["f1"],
            "roc_auc": binary["roc_auc"],
            "pr_auc_average_precision": binary["pr_auc_average_precision"],
            "precision_at_1": ranking["precision_at_1"],
            "map": ranking["map"],
            "delta_f1_vs_original": (
                binary["f1"] - baseline.get("f1", np.nan)
            ),
            "delta_roc_auc_vs_original": (
                binary["roc_auc"] - baseline.get("roc_auc", np.nan)
            ),
            "delta_pr_auc_vs_original": (
                binary["pr_auc_average_precision"]
                - baseline.get("pr_auc_average_precision", np.nan)
            ),
        })
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    root = Path(args.root).expanduser().resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        LOG.error(
            "Output directory is not empty: %s. Use --force to reuse it.",
            output_dir,
        )
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)

    original_profiles, pairs, _, feature_columns = load_and_validate_inputs(root)

    # Ensure every requested protected input exists before spending time
    # training any models.
    variant_profiles = {}
    for variant in args.variants:
        variant_profiles[variant] = load_variant_profiles(
            root, original_profiles, variant
        )

    reports: dict[str, dict[str, Any]] = {}
    for variant in args.variants:
        LOG.info("Preparing pair features: %s", variant)
        pair_frame = build_variant_pair_features(
            variant_profiles[variant],
            pairs,
            feature_columns,
        )

        # Feature and metadata integrity checks.
        if pair_frame["pair_id"].tolist() != pairs["pair_id"].tolist():
            raise AssertionError(f"{variant}: pair ordering changed.")
        if pair_frame["split"].tolist() != pairs["split"].tolist():
            raise AssertionError(f"{variant}: split assignments changed.")
        if pair_frame["label"].tolist() != pairs["label"].tolist():
            raise AssertionError(f"{variant}: labels changed.")

        reports[variant] = train_evaluate_variant(
            variant,
            pair_frame,
            feature_columns,
            output_dir,
            args,
        )

    summary = {
        "dataset": "LINKSOCIAL",
        "evaluation": "matched fixed-pair DeLink evaluation",
        "variants": args.variants,
        "pair_source": "existing data/cross_platform/linksocial/identity_pairs.parquet",
        "split_source": "existing data/cross_platform/linksocial/identity_splits.parquet",
        "feature_generator": "scripts.prepare_linksocial.pair_features",
        "feature_count": len(feature_columns),
        "fixed_pair_count": len(pairs),
        "split_pair_counts": {
            split: int((pairs.split == split).sum())
            for split in ("train", "validation", "test")
        },
        "parameters": {
            "iterations": args.iterations,
            "depth": args.depth,
            "learning_rate": args.learning_rate,
            "early_stopping_rounds": args.early_stopping_rounds,
            "thread_count": args.thread_count,
            "seed": args.seed,
        },
        "runs": reports,
    }

    summary_path = output_dir / "delink_evaluation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    comparison = make_comparison_table(reports)
    comparison_path = output_dir / "delink_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    print("\n=== DELINK CATBOOST TEST COMPARISON ===")
    display_columns = [
        "variant", "f1", "roc_auc", "pr_auc_average_precision",
        "precision_at_1", "map",
        "delta_f1_vs_original", "delta_roc_auc_vs_original",
    ]
    print(comparison[display_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nSaved:")
    print("  Summary:", summary_path)
    print("  Comparison:", comparison_path)
    print("  Per-variant models, metrics, predictions and feature importance:", output_dir)
    print("\nNote: lower attacker metrics indicate reduced linkability.")
    print("      Compare them alongside name readability and edit distance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
