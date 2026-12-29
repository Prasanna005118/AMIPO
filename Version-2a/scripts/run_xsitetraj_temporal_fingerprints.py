
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scipy.spatial.distance import cdist
from scipy.stats import rankdata


# ============================================================
# Configuration
# ============================================================

INPUT_PATH = Path("data/sequences/xsitetraj_gru.parquet")

OUTPUT_DIR = Path(
    "results/attackers/temporal_fingerprints_xsitetraj"
)

MIN_EVENTS = 10
GRID_BINS = 64

PLATFORMS = [
    "facebook",
    "foursquare",
    "twitter",
]

# The five individual distance methods.
DISTANCE_METHODS = [
    "ks",
    "wasserstein",
    "energy",
    "hour_js",
    "weekday_js",
]

ALL_METHODS = DISTANCE_METHODS + ["rank_fusion"]

RANDOM_SEED = 42

# Suppress noisy warnings from dependencies without hiding errors.
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)


# ============================================================
# Column handling
# ============================================================

def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:

    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate

    raise ValueError(
        f"Could not find {description} column. "
        f"Tried: {candidates}. "
        f"Available columns: {list(dataframe.columns)}"
    )


def normalize_platform(value: Any) -> str:
    return str(value).strip().lower()


def normalize_identity(value: Any) -> str:
    return str(value)


def get_timestamp_values(value: Any) -> list[Any]:

    if value is None:
        return []

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (list, tuple, pd.Series)):
        return list(value)

    if isinstance(value, str):
        # Some parquet exports may store arrays as strings.
        # Try JSON first, then leave it as a single timestamp.
        try:
            parsed = json.loads(value)

            if isinstance(parsed, list):
                return parsed

        except (json.JSONDecodeError, TypeError):
            pass

        return [value]

    return [value]


def get_timestamp_flags(
    value: Any,
    expected_length: int,
) -> np.ndarray:

    if value is None:
        return np.zeros(expected_length, dtype=bool)

    if isinstance(value, float) and np.isnan(value):
        return np.zeros(expected_length, dtype=bool)

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return np.zeros(expected_length, dtype=bool)

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if not isinstance(value, (list, tuple, pd.Series)):
        return np.zeros(expected_length, dtype=bool)

    flags = list(value)

    if len(flags) != expected_length:
        raise ValueError(
            "Timestamp and timestamp_flags lengths differ: "
            f"{expected_length} timestamps versus {len(flags)} flags."
        )

    normalized = []

    for flag in flags:

        if isinstance(flag, dict):
            # Support dictionaries containing a boolean flag.
            flag_value = flag.get(
                "flagged",
                flag.get("is_flagged", False),
            )

            normalized.append(bool(flag_value))

        elif isinstance(flag, str):
            normalized.append(
                flag.strip().lower() in {
                    "true",
                    "1",
                    "yes",
                    "flagged",
                }
            )

        else:
            normalized.append(bool(flag))

    return np.asarray(normalized, dtype=bool)


# ============================================================
# Profile construction
# ============================================================

def build_profiles(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:

    identity_col = find_column(
        dataframe,
        [
            "unified_user_id",
            "identity",
            "identity_id",
            "user_id",
        ],
        "identity",
    )

    platform_col = find_column(
        dataframe,
        [
            "platform",
            "platform_name",
            "source_platform",
        ],
        "platform",
    )

    split_col = find_column(
        dataframe,
        [
            "split",
            "dataset_split",
            "partition",
        ],
        "split",
    )

    timestamp_col = find_column(
        dataframe,
        [
            "timestamps",
            "timestamp",
            "event_timestamps",
        ],
        "timestamps",
    )

    flags_col = None

    for candidate in [
        "timestamp_flags",
        "timestamp_flag",
        "event_flags",
    ]:
        if candidate in dataframe.columns:
            flags_col = candidate
            break

    profiles = []

    skipped_too_few_events = 0
    skipped_invalid_timestamps = 0

    for _, row in dataframe.iterrows():

        identity = normalize_identity(
            row[identity_col]
        )

        platform = normalize_platform(
            row[platform_col]
        )

        split = str(row[split_col]).strip().lower()

        if platform not in PLATFORMS:
            continue

        raw_timestamps = get_timestamp_values(
            row[timestamp_col]
        )

        if not raw_timestamps:
            skipped_invalid_timestamps += 1
            continue

        timestamps = pd.to_datetime(
            raw_timestamps,
            errors="coerce",
            utc=True,
        )

        timestamps = pd.DatetimeIndex(timestamps)

        valid = ~timestamps.isna()

        # Exclude flagged timestamp events.
        if flags_col is not None:

            flags = get_timestamp_flags(
                row[flags_col],
                len(timestamps),
            )

            valid &= ~flags

        timestamps = timestamps[valid].sort_values()

        if len(timestamps) < MIN_EVENTS:
            skipped_too_few_events += 1
            continue

        # Inter-event gaps in seconds.
        gaps = np.diff(
            timestamps.asi8.astype(np.float64) / 1e9
        )

        # Remove invalid/non-positive intervals.
        gaps = gaps[
            np.isfinite(gaps) & (gaps > 0)
        ]

        if len(gaps) < MIN_EVENTS - 1:
            skipped_too_few_events += 1
            continue

        # Log transformation reduces the effect of very long gaps.
        log_gaps = np.log1p(gaps).astype(np.float32)

        # Activity distribution by hour of day.
        hour_counts = np.bincount(
            timestamps.hour,
            minlength=24,
        ).astype(np.float64)

        hour_hist = hour_counts / max(
            hour_counts.sum(),
            1.0,
        )

        # Activity distribution by weekday.
        weekday_counts = np.bincount(
            timestamps.day_of_week,
            minlength=7,
        ).astype(np.float64)

        weekday_hist = weekday_counts / max(
            weekday_counts.sum(),
            1.0,
        )

        profiles.append(
            {
                "identity": identity,
                "platform": platform,
                "split": split,
                "event_count": len(timestamps),
                "log_gaps": log_gaps,
                "hour_hist": hour_hist.astype(np.float32),
                "weekday_hist": weekday_hist.astype(np.float32),
            }
        )

    print("\nPROFILE CONSTRUCTION")
    print("--------------------")
    print(f"Input sequence rows: {len(dataframe):,}")
    print(f"Eligible profiles: {len(profiles):,}")
    print(
        "Skipped (too few valid events): "
        f"{skipped_too_few_events:,}"
    )
    print(
        "Skipped (invalid/missing timestamps): "
        f"{skipped_invalid_timestamps:,}"
    )

    if not profiles:
        raise ValueError(
            "No eligible profiles were constructed. "
            "Check the input columns and timestamp data."
        )

    profile_summary = (
        pd.DataFrame(profiles)
        .groupby(["split", "platform"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nEligible profiles by split and platform:")
    print(profile_summary.to_string())

    return profiles


# ============================================================
# Fixed-length inter-event gap fingerprints
# ============================================================

def prepare_gap_fingerprints(
    profiles: list[dict[str, Any]],
) -> np.ndarray:

    train_gaps = np.concatenate(
        [
            profile["log_gaps"]
            for profile in profiles
            if profile["split"] == "train"
        ]
    )

    if len(train_gaps) == 0:
        raise ValueError(
            "No training inter-event gaps available."
        )

    # Derive the common histogram grid from training data only.
    low = float(train_gaps.min()) - 1e-6
    high = float(train_gaps.max()) + 1e-6

    if high <= low:
        high = low + 1.0

    edges = np.linspace(
        low,
        high,
        GRID_BINS + 1,
    )

    widths = np.diff(edges).astype(np.float64)

    for profile in profiles:

        gaps = np.clip(
            profile["log_gaps"],
            edges[0],
            edges[-1],
        )

        counts, _ = np.histogram(
            gaps,
            bins=edges,
        )

        # Every profile gets exactly GRID_BINS CDF values.
        cdf = np.cumsum(
            counts,
            dtype=np.float64,
        )

        cdf /= max(
            float(cdf[-1]),
            1.0,
        )

        profile["cdf"] = cdf.astype(np.float32)

    return widths


# ============================================================
# Pairwise distance calculations
# ============================================================

def calculate_distances(
    query_profiles: list[dict[str, Any]],
    candidate_profiles: list[dict[str, Any]],
    widths: np.ndarray,
) -> dict[str, np.ndarray]:

    q_cdf = np.stack(
        [
            profile["cdf"]
            for profile in query_profiles
        ]
    )

    c_cdf = np.stack(
        [
            profile["cdf"]
            for profile in candidate_profiles
        ]
    )

    q_hour = np.stack(
        [
            profile["hour_hist"]
            for profile in query_profiles
        ]
    )

    c_hour = np.stack(
        [
            profile["hour_hist"]
            for profile in candidate_profiles
        ]
    )

    q_weekday = np.stack(
        [
            profile["weekday_hist"]
            for profile in query_profiles
        ]
    )

    c_weekday = np.stack(
        [
            profile["weekday_hist"]
            for profile in candidate_profiles
        ]
    )

    if q_cdf.shape[1] != GRID_BINS:
        raise ValueError(
            f"Query CDF shape incorrect: {q_cdf.shape}"
        )

    if c_cdf.shape[1] != GRID_BINS:
        raise ValueError(
            f"Candidate CDF shape incorrect: {c_cdf.shape}"
        )

    # --------------------------------------------------------
    # Kolmogorov-Smirnov distance
    # Maximum absolute difference between CDFs.
    # --------------------------------------------------------

    ks = cdist(
        q_cdf,
        c_cdf,
        metric="chebyshev",
    )

    # --------------------------------------------------------
    # Wasserstein-1 distance
    # Integral of absolute CDF difference.
    # --------------------------------------------------------

    wasserstein = cdist(
        q_cdf * widths,
        c_cdf * widths,
        metric="cityblock",
    )

    # --------------------------------------------------------
    # Energy distance
    # sqrt(2 * integral((F-G)^2 dx)).
    # --------------------------------------------------------

    weighted_q = q_cdf * np.sqrt(widths)
    weighted_c = c_cdf * np.sqrt(widths)

    energy = np.sqrt(2.0) * cdist(
        weighted_q,
        weighted_c,
        metric="euclidean",
    )

    # --------------------------------------------------------
    # Jensen-Shannon distance: hourly activity.
    # --------------------------------------------------------

    hour_js = cdist(
        q_hour,
        c_hour,
        metric="jensenshannon",
    )

    # --------------------------------------------------------
    # Jensen-Shannon distance: weekday activity.
    # --------------------------------------------------------

    weekday_js = cdist(
        q_weekday,
        c_weekday,
        metric="jensenshannon",
    )

    return {
        "ks": ks,
        "wasserstein": wasserstein,
        "energy": energy,
        "hour_js": hour_js,
        "weekday_js": weekday_js,
    }


# ============================================================
# Retrieval evaluation
# ============================================================

def retrieval_metrics(
    distances: np.ndarray,
    query_profiles: list[dict[str, Any]],
    candidate_profiles: list[dict[str, Any]],
) -> dict[str, float]:

    if distances.shape != (
        len(query_profiles),
        len(candidate_profiles),
    ):
        raise ValueError(
            "Distance matrix dimensions do not match profile counts."
        )

    candidate_identity_indices: dict[str, list[int]] = {}

    for index, profile in enumerate(candidate_profiles):

        candidate_identity_indices.setdefault(
            profile["identity"],
            [],
        ).append(index)

    p_at_1_values = []
    p_at_5_values = []
    reciprocal_ranks = []

    evaluated_queries = 0

    for query_index, query in enumerate(query_profiles):

        positive_indices = candidate_identity_indices.get(
            query["identity"],
            [],
        )

        if not positive_indices:
            continue

        # There should normally be exactly one matching profile.
        # If there are duplicates, treat any matching candidate as
        # relevant and use the best matching rank.
        row = distances[query_index]

        positive_distances = row[positive_indices]
        best_positive_distance = float(
            np.min(positive_distances)
        )

        tolerance = max(
            1e-10,
            abs(best_positive_distance) * 1e-9,
        )

        strictly_better = int(
            np.sum(
                row < best_positive_distance - tolerance
            )
        )

        tied = np.isclose(
            row,
            best_positive_distance,
            rtol=1e-9,
            atol=1e-10,
        )

        tie_count = int(tied.sum())

        # Number of positive candidates in the tied group.
        positive_ties = sum(
            bool(tied[index])
            for index in positive_indices
        )

        if tie_count == 0:
            continue

        evaluated_queries += 1

        # Tie-aware P@1.
        if strictly_better == 0:
            p_at_1 = positive_ties / tie_count
        else:
            p_at_1 = 0.0

        p_at_1_values.append(p_at_1)

        # Tie-aware P@5.
        remaining_slots = max(
            0,
            5 - strictly_better,
        )

        p_at_5 = min(
            positive_ties,
            remaining_slots,
        ) / min(
            5,
            len(candidate_profiles),
        )

        p_at_5_values.append(p_at_5)

        # Expected reciprocal rank for a positive candidate
        # randomly positioned within the tied group.
        if strictly_better == 0:
            first_rank = strictly_better + 1
            last_rank = strictly_better + tie_count

            expected_reciprocal_rank = (
                sum(
                    1.0 / rank
                    for rank in range(
                        first_rank,
                        last_rank + 1,
                    )
                )
                / tie_count
            ) * positive_ties

        else:
            # All tied positions are after the strictly better
            # candidates. A matching candidate is equally likely
            # to occupy any position within the tie.
            first_rank = strictly_better + 1
            last_rank = strictly_better + tie_count

            expected_reciprocal_rank = (
                positive_ties
                / tie_count
                * sum(
                    1.0 / rank
                    for rank in range(
                        first_rank,
                        last_rank + 1,
                    )
                )
            )

        reciprocal_ranks.append(
            expected_reciprocal_rank
        )

    if evaluated_queries == 0:
        return {
            "queries": 0,
            "p_at_1": np.nan,
            "p_at_5": np.nan,
            "map": np.nan,
            "mrr": np.nan,
        }

    mean_p_at_1 = float(
        np.mean(p_at_1_values)
    )

    mean_p_at_5 = float(
        np.mean(p_at_5_values)
    )

    mean_reciprocal_rank = float(
        np.mean(reciprocal_ranks)
    )

    # With one relevant identity per query, MAP equals MRR.
    return {
        "queries": evaluated_queries,
        "p_at_1": mean_p_at_1,
        "p_at_5": mean_p_at_5,
        "map": mean_reciprocal_rank,
        "mrr": mean_reciprocal_rank,
    }


# ============================================================
# Rank fusion
# ============================================================

def build_rank_fusion(
    distance_matrices: dict[str, np.ndarray],
) -> np.ndarray:

    rank_matrices = []

    for method in DISTANCE_METHODS:

        matrix = distance_matrices[method]

        # Smaller distance means a better candidate.
        ranks = rankdata(
            matrix,
            axis=1,
            method="average",
        )

        candidate_count = matrix.shape[1]

        if candidate_count > 1:
            ranks = (
                ranks - 1.0
            ) / (
                candidate_count - 1.0
            )

        else:
            ranks = np.zeros_like(
                ranks,
                dtype=np.float64,
            )

        rank_matrices.append(ranks)

    # Average normalized ranks across the five signals.
    return np.mean(
        np.stack(rank_matrices),
        axis=0,
    )


# ============================================================
# Evaluation of one retrieval direction
# ============================================================

def evaluate_direction(
    profiles: list[dict[str, Any]],
    widths: np.ndarray,
    source_platform: str,
    target_platform: str,
    split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:

    query_profiles = [
        profile
        for profile in profiles
        if profile["platform"] == source_platform
        and profile["split"] == split
    ]

    candidate_profiles = [
        profile
        for profile in profiles
        if profile["platform"] == target_platform
        and profile["split"] == split
    ]

    candidate_identities = {
        profile["identity"]
        for profile in candidate_profiles
    }

    # Keep only queries for which a corresponding target-platform
    # identity exists in the candidate population.
    query_profiles = [
        profile
        for profile in query_profiles
        if profile["identity"] in candidate_identities
    ]

    if not query_profiles or not candidate_profiles:
        return [], []

    distance_matrices = calculate_distances(
        query_profiles,
        candidate_profiles,
        widths,
    )

    distance_matrices["rank_fusion"] = build_rank_fusion(
        distance_matrices
    )

    metric_rows = []
    query_rows = []

    for method in ALL_METHODS:

        matrix = distance_matrices[method]

        metrics = retrieval_metrics(
            matrix,
            query_profiles,
            candidate_profiles,
        )

        metric_rows.append(
            {
                "split": split,
                "source_platform": source_platform,
                "target_platform": target_platform,
                "method": method,
                **metrics,
            }
        )

        # Record individual query rankings for later inspection.
        for query_index, query in enumerate(query_profiles):

            row = matrix[query_index]

            order = np.argsort(
                row,
                kind="stable",
            )

            positive_indices = [
                index
                for index, candidate in enumerate(candidate_profiles)
                if candidate["identity"] == query["identity"]
            ]

            positive_ranks = [
                int(np.where(order == index)[0][0]) + 1
                for index in positive_indices
            ]

            best_positive_rank = (
                min(positive_ranks)
                if positive_ranks
                else None
            )

            query_rows.append(
                {
                    "split": split,
                    "source_platform": source_platform,
                    "target_platform": target_platform,
                    "method": method,
                    "query_identity": query["identity"],
                    "candidate_count": len(candidate_profiles),
                    "positive_rank": best_positive_rank,
                    "positive_found_at_1": (
                        best_positive_rank == 1
                        if best_positive_rank is not None
                        else False
                    ),
                    "positive_found_at_5": (
                        best_positive_rank <= 5
                        if best_positive_rank is not None
                        else False
                    ),
                    "top_candidate_identity": (
                        candidate_profiles[order[0]]["identity"]
                    ),
                    "top_candidate_distance": float(
                        row[order[0]]
                    ),
                    "positive_distance": (
                        float(
                            row[
                                positive_indices[
                                    np.argmin(
                                        row[positive_indices]
                                    )
                                ]
                            ]
                        )
                        if positive_indices
                        else np.nan
                    ),
                }
            )

    return metric_rows, query_rows


# ============================================================
# Main experiment
# ============================================================

def main():

    np.random.seed(RANDOM_SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("XSITETRAJ TEMPORAL FINGERPRINT ATTACKER")
    print("=" * 65)

    print(f"\nInput: {INPUT_PATH}")
    print(f"Output: {OUTPUT_DIR}")

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    dataframe = pd.read_parquet(
        INPUT_PATH
    )

    print(
        f"\nLoaded {len(dataframe):,} sequence records."
    )

    profiles = build_profiles(
        dataframe
    )

    widths = prepare_gap_fingerprints(
        profiles
    )

    all_metric_rows = []
    all_query_rows = []

    splits = [
        "validation",
        "test",
    ]

    platform_directions = [
        (source, target)
        for source in PLATFORMS
        for target in PLATFORMS
        if source != target
    ]

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION")
    print("=" * 65)

    for split in splits:

        print(f"\nEvaluating split: {split}")

        for source_platform, target_platform in platform_directions:

            metric_rows, query_rows = evaluate_direction(
                profiles=profiles,
                widths=widths,
                source_platform=source_platform,
                target_platform=target_platform,
                split=split,
            )

            all_metric_rows.extend(
                metric_rows
            )

            all_query_rows.extend(
                query_rows
            )

            if metric_rows:

                print(
                    f"  {source_platform:12s} -> "
                    f"{target_platform:12s} | "
                    f"queries={metric_rows[0]['queries']:4d} | "
                    f"candidates={len([p for p in profiles if p['platform'] == target_platform and p['split'] == split]):5d}"
                )

            else:

                print(
                    f"  {source_platform:12s} -> "
                    f"{target_platform:12s} | "
                    "No eligible queries/candidates"
                )

    if not all_metric_rows:
        raise RuntimeError(
            "No retrieval evaluations were completed. "
            "Check platform names and split labels."
        )

    metrics_df = pd.DataFrame(
        all_metric_rows
    )

    query_df = pd.DataFrame(
        all_query_rows
    )

    # ========================================================
    # Validation-based model selection
    # ========================================================

    validation_df = metrics_df[
        metrics_df["split"] == "validation"
    ]

    test_df = metrics_df[
        metrics_df["split"] == "test"
    ]

    validation_summary = (
        validation_df
        .groupby("method")
        .agg(
            validation_p_at_1=("p_at_1", "mean"),
            validation_p_at_5=("p_at_5", "mean"),
            validation_map=("map", "mean"),
            validation_mrr=("mrr", "mean"),
            validation_queries=("queries", "sum"),
        )
        .reset_index()
    )

    # P@1 is the primary selection metric.
    # MAP is the tie-breaker.
    validation_summary = validation_summary.sort_values(
        by=[
            "validation_p_at_1",
            "validation_map",
        ],
        ascending=[
            False,
            False,
        ],
    ).reset_index(drop=True)

    selected_method = str(
        validation_summary.iloc[0]["method"]
    )

    print("\n" + "=" * 65)
    print("VALIDATION MODEL SELECTION")
    print("=" * 65)

    print(
        validation_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(
        f"\nSelected method: {selected_method}"
    )

    # ========================================================
    # Overall metrics by method and split
    # ========================================================

    overall_rows = []

    for split in splits:

        split_df = metrics_df[
            metrics_df["split"] == split
        ]

        for method in ALL_METHODS:

            method_df = split_df[
                split_df["method"] == method
            ]

            if method_df.empty:
                continue

            # Macro-average across the six platform directions.
            # Also retain total query count.
            overall_rows.append(
                {
                    "split": split,
                    "method": method,
                    "p_at_1": method_df["p_at_1"].mean(),
                    "p_at_5": method_df["p_at_5"].mean(),
                    "map": method_df["map"].mean(),
                    "mrr": method_df["mrr"].mean(),
                    "total_queries": method_df["queries"].sum(),
                    "directions_evaluated": len(method_df),
                    "selected_on_validation": (
                        method == selected_method
                    ),
                }
            )

    overall_df = pd.DataFrame(
        overall_rows
    )

    # ========================================================
    # Save outputs
    # ========================================================

    metrics_path = (
        OUTPUT_DIR / "metrics_by_direction.csv"
    )

    overall_path = (
        OUTPUT_DIR / "overall_metrics.csv"
    )

    query_path = (
        OUTPUT_DIR / "query_results.csv"
    )

    selection_path = (
        OUTPUT_DIR / "selection.json"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    overall_df.to_csv(
        overall_path,
        index=False,
    )

    query_df.to_csv(
        query_path,
        index=False,
    )

    selection = {
        "selected_method": selected_method,
        "selection_metric": "validation_p_at_1",
        "tie_breaker": "validation_map",
        "grid_bins": GRID_BINS,
        "minimum_events": MIN_EVENTS,
        "distance_methods": DISTANCE_METHODS,
        "platforms": PLATFORMS,
        "splits": splits,
        "validation_ranking": validation_summary.to_dict(
            orient="records"
        ),
    }

    with open(
        selection_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            selection,
            file,
            indent=4,
            allow_nan=False,
        )

    # ========================================================
    # Final report
    # ========================================================

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    print(
        overall_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 65)
    print("SELECTED METHOD — PER-DIRECTION RESULTS")
    print("=" * 65)

    selected_test = test_df[
        test_df["method"] == selected_method
    ]

    if not selected_test.empty:

        print(
            selected_test[
                [
                    "source_platform",
                    "target_platform",
                    "queries",
                    "p_at_1",
                    "p_at_5",
                    "map",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

    selected_overall_test = overall_df[
        (overall_df["split"] == "test")
        & (overall_df["method"] == selected_method)
    ]

    if not selected_overall_test.empty:

        result = selected_overall_test.iloc[0]

        print("\nSelected method test performance:")
        print(
            f"  P@1:  {result['p_at_1']:.4f}"
        )
        print(
            f"  P@5:  {result['p_at_5']:.4f}"
        )
        print(
            f"  MAP:  {result['map']:.4f}"
        )
        print(
            f"  MRR:  {result['mrr']:.4f}"
        )

    print("\nSaved outputs:")
    print(f"  {metrics_path}")
    print(f"  {overall_path}")
    print(f"  {query_path}")
    print(f"  {selection_path}")

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()

