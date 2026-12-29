import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    ks_2samp,
    wasserstein_distance,
    energy_distance,
    cramervonmises_2samp,
)

from attackers.common import ROOT
from attackers.behavioural.temporal_fingerprints.dataset import (
    load_temporal_dataset,
)


PROCESSED_DIR = (
    ROOT / "data/behavioural/temporal_fingerprints/processed"
)

SPLIT_PATH = PROCESSED_DIR / "identity_splits.parquet"

RESULT_DIR = (
    ROOT
    / "results/attackers/temporal_fingerprints/statistical_distance_comparison"
)

RANKINGS_DIR = RESULT_DIR / "rankings"
METRICS_DIR = RESULT_DIR / "metrics"

PLATFORM_PAIRS = [
    ("instagram", "telegram"),
    ("instagram", "twitter"),
    ("telegram", "twitter"),
]

SPLITS = ["train", "validation", "test"]

TOP_K_VALUES = [1, 5, 10, 20, 30, 50, 100, 200, 500, 1000]


# ---------------------------------------------------------
# DISTANCE FUNCTIONS
# ---------------------------------------------------------

def calculate_distances(profile_a, profile_b):
    """
    Compare raw and log-transformed inter-event gap distributions.

    Identity labels are never used in distance calculations.
    Lower distance means greater similarity.
    """

    a = np.asarray(profile_a.gaps, dtype=np.float64)
    b = np.asarray(profile_b.gaps, dtype=np.float64)

    if len(a) == 0 or len(b) == 0:
        raise ValueError("Cannot compare empty gap distributions.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite inter-event gaps.")

    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("Inter-event gaps cannot be negative.")

    # Log transformation
    log_a = np.log1p(a)
    log_b = np.log1p(b)

    return {
        # Existing reference methods
        "ks": float(
            ks_2samp(a, b, alternative="two-sided", method="auto").statistic
        ),

        "cramervonmises": float(
            cramervonmises_2samp(a, b).statistic
        ),

        # Experiment 1: Raw Wasserstein
        "wasserstein": float(
            wasserstein_distance(a, b)
        ),

        # Experiment 2: Log Wasserstein
        "wasserstein_log": float(
            wasserstein_distance(log_a, log_b)
        ),

        # Experiment 3: Raw Energy
        "energy": float(
            energy_distance(a, b)
        ),

        # Experiment 4: Log Energy
        "energy_log": float(
            energy_distance(log_a, log_b)
        ),
    }


# ---------------------------------------------------------
# TIE-AWARE RETRIEVAL METRICS
# ---------------------------------------------------------

def evaluate_query_direction(
    frame,
    query_column,
    candidate_column,
    distance_column,
):
    """
    Evaluate one retrieval direction.

    Assumes exactly one relevant candidate per eligible query.
    Equal distances receive expected reciprocal rank under
    uniformly random ordering within the tied block.
    """

    query_results = []

    total_queries = int(frame[query_column].nunique())

    for query_id, group in frame.groupby(query_column):

        positive = group[group["label"] == 1]

        if positive.empty:
            continue

        if len(positive) != 1:
            raise ValueError(
                f"Expected one positive for query {query_id}; "
                f"found {len(positive)}."
            )

        positive_distance = float(
            positive[distance_column].iloc[0]
        )

        better_count = int(
            (group[distance_column] < positive_distance).sum()
        )

        tie_count = int(
            (group[distance_column] == positive_distance).sum()
        )

        first_rank = better_count + 1
        last_rank = better_count + tie_count

        expected_rr = float(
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
            "average_precision": expected_rr,
            "reciprocal_rank": expected_rr,
            "positive_rank_best": first_rank,
            "positive_rank_worst": last_rank,
            "positive_tie_size": tie_count,
            "candidate_count": int(len(group)),
        })

    if not query_results:
        return {
            "total_queries": total_queries,
            "eligible_queries": 0,
            "ineligible_queries": total_queries,
            "precision_at_1": None,
            "map": None,
            "mrr": None,
        }

    results = pd.DataFrame(query_results)

    eligible = len(results)

    return {
        "total_queries": total_queries,
        "eligible_queries": int(eligible),
        "ineligible_queries": int(total_queries - eligible),
        "precision_at_1": float(
            results["precision_at_1"].mean()
        ),
        "map": float(
            results["average_precision"].mean()
        ),
        "mrr": float(
            results["reciprocal_rank"].mean()
        ),
    }


def evaluate_retrieval(frame, distance_column):
    """
    Evaluate each platform pair in both retrieval directions.
    """

    results = {}

    for pair_name in [
        f"{a}__{b}" for a, b in PLATFORM_PAIRS
    ]:

        pair_frame = frame[
            frame["platform_pair"] == pair_name
        ]

        if pair_frame.empty:
            continue

        a_to_b = evaluate_query_direction(
            pair_frame,
            query_column="profile_a",
            candidate_column="profile_b",
            distance_column=distance_column,
        )

        b_to_a = evaluate_query_direction(
            pair_frame,
            query_column="profile_b",
            candidate_column="profile_a",
            distance_column=distance_column,
        )

        results[pair_name] = {
            "candidate_pairs": int(len(pair_frame)),
            "positive_pairs": int(pair_frame["label"].sum()),
            "a_to_b": a_to_b,
            "b_to_a": b_to_a,
        }

    return results


# ---------------------------------------------------------
# ORIGINAL NOTEBOOK'S GLOBAL TOP-K EVALUATION
# ---------------------------------------------------------

def evaluate_global_top_k(frame, distance_column):
    """
    Reproduce the original notebook's global top-k accuracy.

    Candidates are sorted by ascending distance.
    Equal-distance ordering is deterministic using profile IDs.

    This is a supplementary metric, not a replacement
    for per-query MAP/P@1.
    """

    ranked = frame.sort_values(
        [
            distance_column,
            "profile_a",
            "profile_b",
        ],
        ascending=[True, True, True],
        kind="mergesort",
    )

    results = []

    for k in TOP_K_VALUES:

        if k > len(ranked):
            continue

        top_k = ranked.iloc[:k]

        results.append({
            "k": k,
            "pairs_considered": int(len(top_k)),
            "correct_pairs": int(top_k["label"].sum()),
            "accuracy_at_k": float(top_k["label"].mean()),
        })

    return results


# ---------------------------------------------------------
# DATASET AND SPLIT VALIDATION
# ---------------------------------------------------------

def validate_splits(dataset, splits):
    required = {"profile_id", "split"}

    if not required.issubset(splits.columns):
        raise ValueError(
            f"Split file must contain {sorted(required)}."
        )

    if splits["profile_id"].duplicated().any():
        raise ValueError("Duplicate profile IDs in split file.")

    if splits["split"].isna().any():
        raise ValueError("Missing split assignments.")

    if set(splits["split"].unique()) != set(SPLITS):
        raise ValueError("Unexpected split names.")

    dataset_ids = {
        int(profile.profile_id)
        for profile in dataset.profiles
    }

    split_ids = set(
        splits["profile_id"].astype(int)
    )

    if dataset_ids != split_ids:
        raise ValueError(
            "Dataset profile IDs do not match split assignments."
        )

    return {
        int(row.profile_id): row.split
        for row in splits.itertuples(index=False)
    }


# ---------------------------------------------------------
# BUILD ALL DISTANCE RANKINGS
# ---------------------------------------------------------

def build_distance_rankings(dataset, split_map):
    """
    Compute every cross-platform candidate pair within
    its existing identity-disjoint partition.

    Identity is used only for the binary relevance label.
    """

    rows = []

    for platform_a, platform_b in PLATFORM_PAIRS:

        print(
            f"\nComputing distances: "
            f"{platform_a} vs {platform_b}"
        )

        profiles_a = [
            p for p in dataset.profiles
            if p.platform == platform_a
        ]

        profiles_b = [
            p for p in dataset.profiles
            if p.platform == platform_b
        ]

        for profile_a in profiles_a:

            split_a = split_map[int(profile_a.profile_id)]

            for profile_b in profiles_b:

                split_b = split_map[int(profile_b.profile_id)]

                # Never compare profiles across partitions.
                if split_a != split_b:
                    continue

                distances = calculate_distances(
                    profile_a,
                    profile_b,
                )

                record = {
                    "profile_a": int(profile_a.profile_id),
                    "profile_b": int(profile_b.profile_id),
                    "platform_a": platform_a,
                    "platform_b": platform_b,
                    "platform_pair": (
                        f"{platform_a}__{platform_b}"
                    ),
                    "split": split_a,

                    # Identity is used exclusively for evaluation.
                    "label": int(
                        profile_a.identity == profile_b.identity
                    ),
                }

                record.update(distances)
                rows.append(record)

        print("Completed candidate comparisons.")

    frame = pd.DataFrame(rows)

    if frame.empty:
        raise ValueError("No candidate pairs generated.")

    if frame.duplicated(
        ["profile_a", "profile_b", "platform_pair", "split"]
    ).any():
        raise ValueError("Duplicate candidate pairs.")

    distance_columns = [
        "ks",
        "wasserstein",
        "energy",
        "cramervonmises",
    ]

    if not np.isfinite(
        frame[distance_columns].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Non-finite distance values.")

    return frame


# ---------------------------------------------------------
# MAIN EXPERIMENT
# ---------------------------------------------------------

def run_distance_baselines():

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    RANKINGS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_temporal_dataset()

    splits = pd.read_parquet(SPLIT_PATH)

    split_map = validate_splits(dataset, splits)

    print("\n========== DATASET ==========")
    print("Profiles:", len(dataset.profiles))
    print("Split assignments:", len(split_map))

    rankings = build_distance_rankings(
        dataset,
        split_map,
    )

    print("\n========== CANDIDATE DISTRIBUTION ==========")

    for split_name in SPLITS:

        subset = rankings[
            rankings["split"] == split_name
        ]

        print(
            f"{split_name}: "
            f"{len(subset)} candidates, "
            f"{int(subset['label'].sum())} positives, "
            f"{int((subset['label'] == 0).sum())} negatives"
        )

    methods = [
        "ks",
        "wasserstein",
        "wasserstein_log",
        "energy",
        "energy_log",
        "cramervonmises",
    ]

    summary = {
        "dataset": dataset.summary,
        "method": "raw_and_log_transformed_inter_event_gap_distribution_distances",
        "ranking_rule": "lower_distance_is_more_similar",
        "split_strategy": "existing_identity_disjoint_70_15_15",
        "methods": {},
    }

    for method in methods:

        print(f"\n========== {method.upper()} ==========")

        method_summary = {}

        for split_name in SPLITS:

            subset = rankings[
                rankings["split"] == split_name
            ].copy()

            if subset.empty:
                continue

            retrieval = evaluate_retrieval(
                subset,
                distance_column=method,
            )

            global_top_k = evaluate_global_top_k(
                subset,
                distance_column=method,
            )

            method_summary[split_name] = {
                "candidate_pairs": int(len(subset)),
                "positive_pairs": int(subset["label"].sum()),
                "negative_pairs": int(
                    (subset["label"] == 0).sum()
                ),
                "retrieval": retrieval,
                "global_top_k": global_top_k,
            }

            print(f"\n{split_name.upper()}")

            for pair_name, result in retrieval.items():

                print(f"\n{pair_name}")

                print(
                    "A -> B:",
                    result["a_to_b"],
                )

                print(
                    "B -> A:",
                    result["b_to_a"],
                )

            print("\nGlobal top-k:")
            for result in global_top_k:
                print(result)

        method_summary["all_splits"] = {
            "note": (
                "Combined descriptive results only. "
                "Do not interpret as held-out evaluation."
            ),
        }

        method_summary["all_splits"]["candidate_pairs"] = int(
            len(rankings)
        )

        method_summary["all_splits"]["positive_pairs"] = int(
            rankings["label"].sum()
        )

        method_summary["all_splits"]["retrieval"] = (
            evaluate_retrieval(
                rankings,
                distance_column=method,
            )
        )

        method_summary["all_splits"]["global_top_k"] = (
            evaluate_global_top_k(
                rankings,
                distance_column=method,
            )
        )

        method_summary["all_splits"]["warning"] = (
            "Descriptive full-dataset result; not a held-out test."
        )

        method_summary["all_splits"].pop("note")

        summary["methods"][method] = method_summary

    # Save one combined ranking file with every method.
    rankings.to_parquet(
        RANKINGS_DIR / "all_distance_rankings.parquet",
        index=False,
    )

    # Save separate method rankings for convenient analysis.
    for method in methods:

        method_frame = rankings[
            [
                "profile_a",
                "profile_b",
                "platform_a",
                "platform_b",
                "platform_pair",
                "split",
                "label",
                method,
            ]
        ].copy()

        method_frame = method_frame.rename(
            columns={method: "distance"}
        )

        method_frame.to_parquet(
            RANKINGS_DIR / f"{method}_rankings.parquet",
            index=False,
        )

    with (
        METRICS_DIR / "distance_baseline_metrics.json"
    ).open("w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== DISTANCE BASELINES COMPLETE ==========")
    print("Rankings:", RANKINGS_DIR)
    print(
        "Metrics:",
        METRICS_DIR / "distance_baseline_metrics.json",
    )

    return summary


if __name__ == "__main__":
    run_distance_baselines()
