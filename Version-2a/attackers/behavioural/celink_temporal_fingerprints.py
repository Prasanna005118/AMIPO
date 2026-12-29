from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import (
    ks_2samp,
    wasserstein_distance,
    energy_distance,
    cramervonmises_2samp,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

CELINK_ROOT = Path.home() / "Downloads" / "dataset"

# Results are kept separate from the HMM experiment.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "results" / "attackers" / "celink_temporal_fingerprints"

VARIANTS = {
    "flickr_yelp": {
        "folder": "flickr_yelp",
        "first_platform": "flickr",
        "second_platform": "yelp",
        "first_timeline": "foursquare_checkins",
        "second_timeline_candidates": (
            "twitter_uid_tweets",
            "twitter_uid_tweeets",
        ),
    },
    "foursquare_twitter": {
        "folder": "foursquare_twitter",
        "first_platform": "foursquare",
        "second_platform": "twitter",
        "first_timeline": "foursquare_checkins",
        "second_timeline_candidates": (
            "twitter_uid_tweeets",
            "twitter_uid_tweets",
        ),
    },
}

# The paper-style cohort and a lower minimum-event cohort.
MIN_EVENT_COHORTS = {
    "min_2_events": 2,
    "min_20_events": 20,
}

TOP_K_VALUES = (1, 5, 10)


# ---------------------------------------------------------------------
# CELink loading and timestamp extraction
# ---------------------------------------------------------------------

def load_pickle(path: Path):
    """Load trusted CELink Python-2-era pickle files under Python 3."""
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def decode_id(value) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.decode("latin1")
    return str(value)


def find_existing_file(folder: Path, candidates) -> Path:
    for filename in candidates:
        path = folder / filename
        if path.exists():
            return path
    raise FileNotFoundError(
        f"None of these files exist in {folder}: {list(candidates)}"
    )


def parse_timestamp(value):
    if isinstance(value, datetime):
        return value

    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()

    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).to_pydatetime()

    if isinstance(value, bytes):
        value = value.decode("latin1")

    if isinstance(value, str):
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            return None
        return parsed.to_pydatetime()

    if isinstance(value, (int, float, np.integer, np.floating)):
        # Numeric timestamps are treated as Unix seconds.
        try:
            return datetime.fromtimestamp(float(value))
        except (OverflowError, OSError, ValueError):
            return None

    return None


def extract_event_timestamp(event):
    """
    CELink timeline layouts:
      Foursquare/Flickr: [venue-or-empty, timestamp, text]
      Twitter/Yelp:      [text, timestamp]

    In both layouts the timestamp is the second element.
    """
    if isinstance(event, dict):
        for key in (
            "timestamp",
            "time",
            "datetime",
            "created_at",
            "date",
        ):
            if key in event:
                return parse_timestamp(event[key])
        return None

    if isinstance(event, (list, tuple, np.ndarray)) and len(event) >= 2:
        return parse_timestamp(event[1])

    return None


def timeline_to_gaps(timeline: dict) -> dict[str, np.ndarray]:
    """
    Return account_id -> sorted inter-event gaps in seconds.

    Accounts with fewer than two valid timestamps receive an empty array.
    """
    output = {}

    for raw_account_id, events in timeline.items():
        account_id = decode_id(raw_account_id)
        timestamps = []

        for event in events:
            timestamp = extract_event_timestamp(event)
            if timestamp is not None:
                timestamps.append(timestamp)

        timestamps.sort()

        if len(timestamps) < 2:
            output[account_id] = np.asarray([], dtype=np.float64)
            continue

        values = np.asarray(
            [
                (timestamps[i + 1] - timestamps[i]).total_seconds()
                for i in range(len(timestamps) - 1)
            ],
            dtype=np.float64,
        )

        # Negative gaps should not occur after sorting, but guard anyway.
        values = values[np.isfinite(values) & (values >= 0)]
        output[account_id] = values

    return output


def load_variant(variant_name: str):
    config = VARIANTS[variant_name]
    folder = CELINK_ROOT / config["folder"]

    if not folder.is_dir():
        raise FileNotFoundError(f"CELink folder not found: {folder}")

    x_test = load_pickle(folder / "x_test")
    y_test = np.asarray(
        load_pickle(folder / "y_test"),
        dtype=np.int64,
    )

    first_path = folder / config["first_timeline"]
    second_path = find_existing_file(
        folder,
        config["second_timeline_candidates"],
    )

    first_timeline = load_pickle(first_path)
    second_timeline = load_pickle(second_path)

    first_gaps = timeline_to_gaps(first_timeline)
    second_gaps = timeline_to_gaps(second_timeline)

    pairs = []
    for pair in x_test:
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise ValueError(f"Unexpected CELink pair: {pair!r}")
        pairs.append((decode_id(pair[0]), decode_id(pair[1])))

    if len(pairs) != len(y_test):
        raise ValueError("x_test and y_test lengths do not match.")

    return {
        "name": variant_name,
        "first_platform": config["first_platform"],
        "second_platform": config["second_platform"],
        "pairs": pairs,
        "labels": y_test,
        "first_gaps": first_gaps,
        "second_gaps": second_gaps,
    }


# ---------------------------------------------------------------------
# Temporal fingerprint distance functions
# ---------------------------------------------------------------------

def transform_gaps(gaps: np.ndarray, transform: str) -> np.ndarray:
    gaps = np.asarray(gaps, dtype=np.float64)
    gaps = gaps[np.isfinite(gaps) & (gaps >= 0)]

    if transform == "raw":
        return gaps

    if transform == "log":
        return np.log1p(gaps)

    raise ValueError(f"Unknown gap transform: {transform}")


def temporal_distance(a: np.ndarray, b: np.ndarray, method: str) -> float:
    """
    Lower values mean more similar distributions for every method.
    """
    if len(a) == 0 or len(b) == 0:
        return np.inf

    if method == "ks":
        return float(ks_2samp(a, b, alternative="two-sided").statistic)

    if method == "wasserstein":
        return float(wasserstein_distance(a, b))

    if method == "energy":
        return float(energy_distance(a, b))

    if method == "cvm":
        return float(cramervonmises_2samp(a, b).statistic)

    raise ValueError(f"Unknown distance method: {method}")


# ---------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------

def average_precision_for_query(ranked_labels: np.ndarray) -> float:
    relevant_positions = np.flatnonzero(ranked_labels == 1)

    if len(relevant_positions) == 0:
        return np.nan

    precisions = []
    for rank, position in enumerate(relevant_positions, start=1):
        # position is zero-based; rank position in list is position + 1.
        precisions.append(rank / (position + 1))

    return float(np.mean(precisions))


def evaluate_rankings(ranking_frame: pd.DataFrame) -> dict:
    """
    Evaluate each first-platform account as a query.

    Only candidate pairs explicitly present in CELink x_test/y_test are
    ranked. This is a closed-world evaluation over labelled test candidates.
    """
    per_query = []

    for query_id, group in ranking_frame.groupby("query_id", sort=False):
        group = group.sort_values(
            ["score", "candidate_id"],
            ascending=[False, True],
            kind="mergesort",
        )

        labels = group["label"].to_numpy(dtype=np.int64)

        # Queries without a known positive in their labelled candidate set
        # cannot contribute to retrieval metrics.
        if not np.any(labels == 1):
            continue

        ap = average_precision_for_query(labels)
        first_relevant = np.flatnonzero(labels == 1)[0]

        row = {
            "query_id": query_id,
            "candidate_count": int(len(group)),
            "relevant_count": int(np.sum(labels == 1)),
            "average_precision": float(ap),
            "p_at_1": float(labels[0] == 1),
            "reciprocal_rank": float(1.0 / (first_relevant + 1)),
        }

        for k in TOP_K_VALUES:
            row[f"p_at_{k}"] = float(
                np.sum(labels[:k]) / min(k, len(labels))
            )

        per_query.append(row)

    if not per_query:
        return {
            "queries_evaluated": 0,
            "map": None,
            "p_at_1": None,
            "mrr": None,
            **{f"p_at_{k}": None for k in TOP_K_VALUES},
        }

    query_frame = pd.DataFrame(per_query)

    result = {
        "queries_evaluated": int(len(query_frame)),
        "map": float(query_frame["average_precision"].mean()),
        "p_at_1": float(query_frame["p_at_1"].mean()),
        "mrr": float(query_frame["reciprocal_rank"].mean()),
        "mean_candidates_per_query": float(
            query_frame["candidate_count"].mean()
        ),
    }

    for k in TOP_K_VALUES:
        result[f"p_at_{k}"] = float(query_frame[f"p_at_{k}"].mean())

    return result


# ---------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------

def run_cohort(dataset, cohort_name: str, min_events: int):
    first_gaps = dataset["first_gaps"]
    second_gaps = dataset["second_gaps"]

    first_eligible = {
        account_id: gaps
        for account_id, gaps in first_gaps.items()
        if len(gaps) >= min_events - 1
    }
    second_eligible = {
        account_id: gaps
        for account_id, gaps in second_gaps.items()
        if len(gaps) >= min_events - 1
    }

    # Filter test pairs to accounts satisfying the cohort event minimum.
    eligible_pairs = []
    for (first_id, second_id), label in zip(
        dataset["pairs"], dataset["labels"]
    ):
        if first_id in first_eligible and second_id in second_eligible:
            eligible_pairs.append((first_id, second_id, int(label)))

    if not eligible_pairs:
        print(f"  {cohort_name}: no test pairs satisfy event minimum.")
        return []

    print(
        f"  {cohort_name}: eligible first accounts={len(first_eligible)}, "
        f"second accounts={len(second_eligible)}, "
        f"labelled test pairs={len(eligible_pairs)}"
    )

    records = []

    for transform in ("raw", "log"):
        transformed_first = {
            account_id: transform_gaps(gaps, transform)
            for account_id, gaps in first_eligible.items()
        }
        transformed_second = {
            account_id: transform_gaps(gaps, transform)
            for account_id, gaps in second_eligible.items()
        }

        for method in ("ks", "wasserstein", "energy", "cvm"):
            rows = []

            for first_id, second_id, label in eligible_pairs:
                a = transformed_first[first_id]
                b = transformed_second[second_id]

                distance = temporal_distance(a, b, method)

                if not np.isfinite(distance):
                    continue

                # All methods are converted to a common higher-is-better
                # ranking score. Ranking is equivalent to ascending distance.
                score = -distance

                rows.append({
                    "query_id": first_id,
                    "candidate_id": second_id,
                    "label": label,
                    "distance": float(distance),
                    "score": float(score),
                })

            if not rows:
                continue

            ranking_frame = pd.DataFrame(rows)
            metrics = evaluate_rankings(ranking_frame)

            summary = {
                "dataset": dataset["name"],
                "first_platform": dataset["first_platform"],
                "second_platform": dataset["second_platform"],
                "cohort": cohort_name,
                "minimum_events_per_account": int(min_events),
                "gap_transform": transform,
                "distance_method": method,
                "test_pairs_scored": int(len(ranking_frame)),
                "positive_test_pairs_scored": int(
                    np.sum(ranking_frame["label"] == 1)
                ),
                "negative_test_pairs_scored": int(
                    np.sum(ranking_frame["label"] == 0)
                ),
                **metrics,
            }

            records.append(summary)

            # Save pair-level rankings for inspection.
            ranking_frame = ranking_frame.sort_values(
                ["query_id", "score", "candidate_id"],
                ascending=[True, False, True],
                kind="mergesort",
            )
            ranking_path = (
                OUTPUT_ROOT
                / dataset["name"]
                / cohort_name
                / f"{transform}_{method}_rankings.csv"
            )
            ranking_path.parent.mkdir(parents=True, exist_ok=True)
            ranking_frame.to_csv(ranking_path, index=False)

            print(
                f"    {transform:3s} {method:11s} "
                f"MAP={metrics['map'] if metrics['map'] is not None else float('nan'):.4f} "
                f"P@1={metrics['p_at_1'] if metrics['p_at_1'] is not None else float('nan'):.4f} "
                f"MRR={metrics['mrr'] if metrics['mrr'] is not None else float('nan'):.4f} "
                f"queries={metrics['queries_evaluated']}"
            )

    return records


def run_variant(variant_name: str):
    print("\n" + "=" * 78)
    print(f"CELINK TEMPORAL FINGERPRINTS: {variant_name}")
    print("=" * 78)

    dataset = load_variant(variant_name)

    print(
        f"Loaded {len(dataset['pairs'])} labelled test pairs | "
        f"first timeline accounts={len(dataset['first_gaps'])} | "
        f"second timeline accounts={len(dataset['second_gaps'])}"
    )

    all_records = []

    for cohort_name, min_events in MIN_EVENT_COHORTS.items():
        all_records.extend(
            run_cohort(dataset, cohort_name, min_events)
        )

    output_dir = OUTPUT_ROOT / variant_name
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(all_records, handle, indent=2)

    if all_records:
        summary_frame = pd.DataFrame(all_records)
        summary_frame.to_csv(
            output_dir / "summary.csv",
            index=False,
        )

    print(f"Saved results to: {output_dir}")
    return all_records


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_results = []
    for variant_name in ("flickr_yelp", "foursquare_twitter"):
        all_results.extend(run_variant(variant_name))

    if all_results:
        combined = pd.DataFrame(all_results)
        combined_path = OUTPUT_ROOT / "combined_summary.csv"
        combined.to_csv(combined_path, index=False)

        print("\n" + "=" * 78)
        print("COMBINED RESULTS")
        print("=" * 78)
        columns = [
            "dataset",
            "cohort",
            "gap_transform",
            "distance_method",
            "map",
            "p_at_1",
            "mrr",
            "queries_evaluated",
        ]
        print(
            combined[columns]
            .sort_values(
                ["dataset", "cohort", "map"],
                ascending=[True, True, False],
            )
            .to_string(index=False)
        )
        print(f"\nCombined summary: {combined_path}")
    else:
        print("No ranking results were generated.")


if __name__ == "__main__":
    main()
