
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from attackers.common import ROOT
from attackers.behavioural.temporal_fingerprints.dataset import (
    load_temporal_dataset,
)


RESULT_DIR = (
    ROOT
    / "results/attackers/temporal_fingerprints/ks_baseline"
)

RANKINGS_DIR = RESULT_DIR / "rankings"
METRICS_DIR = RESULT_DIR / "metrics"


def calculate_ks(profile_a, profile_b):
    """
    Calculate the two-sample KS statistic between raw
    inter-event silence distributions.

    Lower KS statistic indicates greater distributional similarity.
    """

    result = ks_2samp(
        profile_a.gaps,
        profile_b.gaps,
        alternative="two-sided",
        method="auto",
    )

    return float(result.statistic)



def calculate_retrieval_metrics(ranked_candidates):
    """
    Calculate expected retrieval metrics under uniformly random
    ordering within equal-KS-score groups.

    The current dataset has exactly one relevant candidate
    for every eligible query.
    """

    relevance = ranked_candidates["relevant"].to_numpy(dtype=np.int32)

    relevant_count = int(relevance.sum())

    if len(relevance) == 0 or relevant_count == 0:
        return None

    if relevant_count != 1:
        raise ValueError(
            "Expected exactly one relevant candidate per query; "
            f"found {relevant_count}."
        )

    positive = ranked_candidates.loc[
        ranked_candidates["relevant"]
    ].iloc[0]

    positive_score = positive["ks_statistic"]

    strictly_better = int(
        (ranked_candidates["ks_statistic"] < positive_score).sum()
    )

    tied_candidates = int(
        (ranked_candidates["ks_statistic"] == positive_score).sum()
    )

    first_rank = strictly_better + 1
    last_rank = strictly_better + tied_candidates

    # Expected reciprocal rank across all possible
    # permutations within the tied block.
    expected_reciprocal_rank = float(
        np.sum(
            1.0 / np.arange(first_rank, last_rank + 1)
        ) / tied_candidates
    )

    # Probability that the relevant candidate occupies rank 1.
    expected_precision_at_1 = (
        1.0 / tied_candidates
        if first_rank == 1
        else 0.0
    )

    return {
        "precision_at_1": float(expected_precision_at_1),
        "average_precision": expected_reciprocal_rank,
        "reciprocal_rank": expected_reciprocal_rank,
        "relevant_candidates": relevant_count,
        "candidate_count": int(len(relevance)),
        "positive_rank_best": first_rank,
        "positive_rank_worst": last_rank,
        "positive_tie_size": tied_candidates,
    }


def build_pairwise_rankings(profiles, platform_a, platform_b):
    """
    Compute KS statistics for every cross-platform profile pair.

    No identity information is used in calculating the KS score.
    Identity labels are used only for relevance evaluation.
    """

    profiles_a = [
        p for p in profiles if p.platform == platform_a
    ]

    profiles_b = [
        p for p in profiles if p.platform == platform_b
    ]

    rows = []

    for profile_a in profiles_a:
        for profile_b in profiles_b:

            ks_statistic = calculate_ks(profile_a, profile_b)

            rows.append({
                "profile_a": profile_a.profile_id,
                "profile_b": profile_b.profile_id,
                "platform_a": platform_a,
                "platform_b": platform_b,
                "ks_statistic": ks_statistic,
                "relevant": bool(
                    profile_a.identity == profile_b.identity
                ),
            })

    return pd.DataFrame(rows)


def evaluate_direction(rankings, query_column, candidate_column):
    """
    Evaluate retrieval in one direction.

    Each query profile ranks every profile from the opposite platform.
    Queries without a ground-truth match are excluded from MAP/MRR/P@1.
    """

    query_results = []

    for query_id, group in rankings.groupby(query_column):

        ranked = group.sort_values(
            ["ks_statistic", candidate_column],
            ascending=[True, True],
            kind="mergesort",
        )

        metrics = calculate_retrieval_metrics(ranked)

        if metrics is None:
            continue

        query_results.append({
            "query_profile": int(query_id),
            **metrics,
        })

    if not query_results:
        return {
            "queries_evaluated": 0,
            "precision_at_1": None,
            "map": None,
            "mrr": None,
        }

    query_frame = pd.DataFrame(query_results)

    return {
        "queries_evaluated": int(len(query_frame)),
        "precision_at_1": float(
            query_frame["precision_at_1"].mean()
        ),
        "map": float(
            query_frame["average_precision"].mean()
        ),
        "mrr": float(
            query_frame["reciprocal_rank"].mean()
        ),
    }


def evaluate_platform_pair(rankings, platform_a, platform_b):
    """
    Evaluate both retrieval directions independently.
    """

    a_to_b = evaluate_direction(
        rankings,
        query_column="profile_a",
        candidate_column="profile_b",
    )

    b_to_a = evaluate_direction(
        rankings,
        query_column="profile_b",
        candidate_column="profile_a",
    )

    return {
        "platform_pair": f"{platform_a}__{platform_b}",
        "candidate_pairs": int(len(rankings)),
        "positive_pairs": int(rankings["relevant"].sum()),
        "negative_pairs": int((~rankings["relevant"]).sum()),
        "a_to_b": a_to_b,
        "b_to_a": b_to_a,
    }


def run_ks_baseline(dataset=None):
    """
    Run the original KS-statistic retrieval baseline.

    This is an unsupervised ranking method:
    - No model fitting.
    - No threshold selection.
    - No identity labels used in similarity calculation.
    - Lower KS statistic ranks higher.
    """

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    RANKINGS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    if dataset is None:
        dataset = load_temporal_dataset()

    profiles = dataset.profiles

    platform_pairs = [
        ("instagram", "telegram"),
        ("instagram", "twitter"),
        ("telegram", "twitter"),
    ]

    all_rankings = []
    pair_results = {}

    for platform_a, platform_b in platform_pairs:

        pair_name = f"{platform_a}__{platform_b}"

        print(f"\nEvaluating {pair_name}...")

        rankings = build_pairwise_rankings(
            profiles,
            platform_a,
            platform_b,
        )

        rankings.to_parquet(
            RANKINGS_DIR / f"{pair_name}.parquet",
            index=False,
        )

        result = evaluate_platform_pair(
            rankings,
            platform_a,
            platform_b,
        )

        pair_results[pair_name] = result
        all_rankings.append(rankings)

        print(
            f"Candidate pairs: {result['candidate_pairs']}"
        )
        print(
            f"Positive pairs: {result['positive_pairs']}"
        )
        print(
            f"A -> B P@1: "
            f"{result['a_to_b']['precision_at_1']}"
        )
        print(
            f"A -> B MAP: "
            f"{result['a_to_b']['map']}"
        )
        print(
            f"B -> A P@1: "
            f"{result['b_to_a']['precision_at_1']}"
        )
        print(
            f"B -> A MAP: "
            f"{result['b_to_a']['map']}"
        )

    combined = pd.concat(all_rankings, ignore_index=True)

    combined.to_parquet(
        RANKINGS_DIR / "all_platform_pairs.parquet",
        index=False,
    )

    summary = {
        "dataset": dataset.summary,
        "method": "two_sample_ks_inter_event_gap_ranking",
        "similarity_rule": "lower_ks_is_more_similar",
        "gap_definition": "consecutive_timestamp_difference_seconds_plus_1",
        "platform_pair_results": pair_results,
        "total_candidate_pairs": int(len(combined)),
        "total_positive_pairs": int(combined["relevant"].sum()),
        "total_negative_pairs": int((~combined["relevant"]).sum()),
    }

    with (METRICS_DIR / "ks_baseline_metrics.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== KS BASELINE COMPLETE ==========")
    print("Total candidate pairs:", len(combined))
    print("Total positive pairs:", int(combined["relevant"].sum()))
    print("Metrics:", METRICS_DIR / "ks_baseline_metrics.json")
    print("Rankings:", RANKINGS_DIR)

    return summary


if __name__ == "__main__":
    run_ks_baseline()
