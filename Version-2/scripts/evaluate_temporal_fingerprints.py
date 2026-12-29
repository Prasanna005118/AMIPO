
# scripts/evaluate_temporal_fingerprints.py

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results/attackers/temporal_fingerprints_xsitetraj/query_results.csv"
OUT = ROOT / "results/evaluation/temporal_fingerprints"


def random_ap_baseline(candidate_count):
    """Expected AP for one positive in a uniformly random ranking."""
    n = int(candidate_count)
    if n <= 0:
        return np.nan
    return sum(1.0 / k for k in range(1, n + 1)) / n


def main():
    df = pd.read_csv(INPUT)

    required = {
        "split", "source_platform", "target_platform", "method",
        "query_identity", "candidate_count", "positive_rank",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["candidate_count"] = pd.to_numeric(
        df["candidate_count"], errors="coerce"
    )
    df["positive_rank"] = pd.to_numeric(
        df["positive_rank"], errors="coerce"
    )

    # A positive rank must be within the candidate gallery.
    valid = (
        df["candidate_count"].gt(0)
        & df["positive_rank"].ge(1)
        & df["positive_rank"].le(df["candidate_count"])
    )

    df["eligible"] = valid
    df["average_precision"] = np.where(
        valid, 1.0 / df["positive_rank"], np.nan
    )
    df["reciprocal_rank"] = df["average_precision"]
    df["random_ap_baseline"] = df["candidate_count"].apply(
        random_ap_baseline
    )
    df["p_at_1"] = np.where(valid, df["positive_rank"].eq(1), np.nan)
    df["p_at_5"] = np.where(valid, df["positive_rank"].le(5), np.nan)

    grouping = [
        "split", "source_platform", "target_platform", "method"
    ]

    summaries = []

    for key, group in df.groupby(grouping, dropna=False):
        eligible = group[group["eligible"]]
        total = len(group)
        n_eligible = len(eligible)

        summaries.append({
            **dict(zip(grouping, key)),
            "total_queries": total,
            "eligible_queries": n_eligible,
            "queries_without_valid_positive": total - n_eligible,
            "coverage": n_eligible / total if total else 0.0,
            "map": (
                float(eligible["average_precision"].mean())
                if n_eligible else None
            ),
            "mrr": (
                float(eligible["reciprocal_rank"].mean())
                if n_eligible else None
            ),
            "random_map_baseline": (
                float(eligible["random_ap_baseline"].mean())
                if n_eligible else None
            ),
            "p_at_1": (
                float(eligible["p_at_1"].mean())
                if n_eligible else None
            ),
            "p_at_5": (
                float(eligible["p_at_5"].mean())
                if n_eligible else None
            ),
            "mean_candidates": (
                float(group["candidate_count"].mean())
                if total else None
            ),
        })

    summary = pd.DataFrame(summaries)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "query_metrics.csv", index=False)
    summary.to_csv(OUT / "summary_by_method_direction.csv", index=False)

    (OUT / "summary.json").write_text(
        json.dumps(summaries, indent=2)
    )

    print("\nTEMPORAL FINGERPRINTS RESULTS")
    print(summary.to_string(index=False))
    print(f"\nSaved to: {OUT}")


if __name__ == "__main__":
    main()

