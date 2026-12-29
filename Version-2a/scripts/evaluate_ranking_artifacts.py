
# scripts/evaluate_ranking_artifacts.py

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/evaluation/ranking_metrics"


def expected_random_ap(n, p):
    """Expected AP of a uniformly random ranking with n candidates and p positives."""
    if n <= 0 or p <= 0:
        return np.nan
    if p >= n:
        return 1.0
    if n == 1:
        return 1.0

    total = 0.0
    for k in range(1, n + 1):
        expected_relevant_at_k = p / n
        expected_previous_relevant = (k - 1) * (p - 1) / (n - 1)
        total += (
            expected_relevant_at_k
            * (1 + expected_previous_relevant)
            / k
        )
    return total / p


def ranking_metrics(frame, query_cols, label_col, score_col):
    required = set(query_cols + [label_col, score_col])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = frame.copy()
    data[label_col] = pd.to_numeric(data[label_col], errors="coerce")
    data[score_col] = pd.to_numeric(data[score_col], errors="coerce")
    data = data.dropna(subset=query_cols + [label_col, score_col])
    data[label_col] = data[label_col].astype(int)

    rows = []
    candidate_counts = []

    for key, group in data.groupby(query_cols, dropna=False, sort=False):
        group = group.sort_values(score_col, ascending=False).reset_index(drop=True)

        n = len(group)
        p = int(group[label_col].sum())
        candidate_counts.append(n)

        if p == 0:
            continue

        relevance = group[label_col].to_numpy()
        cumulative = np.cumsum(relevance)
        positions = np.arange(1, n + 1)

        precision_at_k = cumulative / positions
        ap = float((precision_at_k * relevance).sum() / p)

        first_positive = np.flatnonzero(relevance)
        reciprocal_rank = 1.0 / (first_positive[0] + 1)

        rows.append({
            "query": str(key),
            "candidate_count": n,
            "positive_count": p,
            "average_precision": ap,
            "random_expected_ap": expected_random_ap(n, p),
            "reciprocal_rank": reciprocal_rank,
            "p_at_1": float(relevance[:1].mean()),
            "p_at_5": float(relevance[:5].sum() / min(5, n)),
        })

    query_results = pd.DataFrame(rows)
    total_queries = int(data.groupby(query_cols, dropna=False).ngroups)
    eligible_queries = len(query_results)
    no_positive_queries = total_queries - eligible_queries

    if query_results.empty:
        summary = {
            "total_queries": total_queries,
            "eligible_queries": 0,
            "no_positive_queries": no_positive_queries,
            "coverage": 0.0,
            "map": None,
            "random_map_baseline": None,
            "mrr": None,
            "p_at_1": None,
            "p_at_5": None,
        }
    else:
        summary = {
            "total_queries": total_queries,
            "eligible_queries": eligible_queries,
            "no_positive_queries": no_positive_queries,
            "coverage": eligible_queries / total_queries if total_queries else 0,
            "map": float(query_results.average_precision.mean()),
            "random_map_baseline": float(query_results.random_expected_ap.mean()),
            "mrr": float(query_results.reciprocal_rank.mean()),
            "p_at_1": float(query_results.p_at_1.mean()),
            "p_at_5": float(query_results.p_at_5.mean()),
            "mean_candidates_per_query": float(np.mean(candidate_counts)),
            "min_candidates": int(np.min(candidate_counts)),
            "median_candidates": float(np.median(candidate_counts)),
            "max_candidates": int(np.max(candidate_counts)),
        }

    return summary, query_results, pd.Series(candidate_counts, name="candidate_count")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--query-cols", required=True,
                        help="Comma-separated query grouping columns")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--score-col", default="score")
    parser.add_argument("--name", required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()

    path = Path(args.input)
    if not path.is_absolute():
        path = ROOT / path

    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    print(f"\nInput: {path}")
    print(f"Shape: {frame.shape}")
    print("Columns:", list(frame.columns))

    if args.inspect:
        print("\nSample:")
        print(frame.head(10).to_string(index=False))
        return

    query_cols = [x.strip() for x in args.query_cols.split(",") if x.strip()]
    summary, queries, counts = ranking_metrics(
        frame, query_cols, args.label_col, args.score_col
    )

    OUT.mkdir(parents=True, exist_ok=True)
    queries.to_csv(OUT / f"{args.name}_query_metrics.csv", index=False)
    counts.value_counts().sort_index().rename_axis(
        "candidate_count"
    ).reset_index(name="queries").to_csv(
        OUT / f"{args.name}_candidate_distribution.csv", index=False
    )

    (OUT / f"{args.name}_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nRESULT")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved under: {OUT}")


if __name__ == "__main__":
    main()

