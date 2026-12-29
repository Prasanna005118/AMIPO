
from __future__ import annotations

import json
import pickle
import warnings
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

# ================================================================
# CONFIGURATION
# ================================================================

# Resolve the AMIPO project root before using it for the dataset path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CELINK_ROOT = PROJECT_ROOT  # CELink dataset directory is expected inside the AMIPO project root.

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "attackers"
    / "celink_temporal_experiments"
)

SEED = 42

COHORTS = {
    "min_2_events": 2,
    "min_20_events": 20,
}

TOP_K = (1, 5, 10)

VARIANTS = {
    "flickr_yelp": {
        "folder": "flickr_yelp",
        "first": "flickr",
        "second": "yelp",
        "first_file": "foursquare_checkins",
        "second_files": [
            "twitter_uid_tweets",
            "twitter_uid_tweeets",
        ],
    },
    "foursquare_twitter": {
        "folder": "foursquare_twitter",
        "first": "foursquare",
        "second": "twitter",
        "first_file": "foursquare_checkins",
        "second_files": [
            "twitter_uid_tweeets",
            "twitter_uid_tweets",
        ],
    },
}

METHODS = ("ks", "wasserstein", "energy", "cvm")


# ================================================================
# DATA LOADING
# ================================================================

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def decode_id(value):
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.decode("latin1")
    return str(value)


def find_file(folder, candidates):
    for name in candidates:
        path = folder / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find any of {candidates} in {folder}"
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
        parsed = pd.to_datetime(
            value,
            errors="coerce",
            utc=True,
        )
        if pd.isna(parsed):
            return None
        return parsed.to_pydatetime()

    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return datetime.fromtimestamp(float(value))
        except (ValueError, OverflowError, OSError):
            return None

    return None


def extract_timestamp(event):
    # CELink event layouts:
    # First platform: [venue/empty, timestamp, text]
    # Second platform: [text, timestamp]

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

    if isinstance(event, (list, tuple, np.ndarray)):
        if len(event) >= 2:
            return parse_timestamp(event[1])

    return None


def load_timeline(path):
    raw = load_pickle(path)
    output = {}

    for account_id, events in raw.items():
        account_id = decode_id(account_id)

        timestamps = []

        for event in events:
            timestamp = extract_timestamp(event)
            if timestamp is not None:
                timestamps.append(timestamp)

        timestamps.sort()

        if not timestamps:
            continue

        # Convert to Unix seconds.
        seconds = np.asarray(
            [t.timestamp() for t in timestamps],
            dtype=np.float64,
        )

        # Remove duplicate timestamps.
        seconds = np.unique(seconds)

        if len(seconds) < 2:
            gaps = np.asarray([], dtype=np.float64)
        else:
            gaps = np.diff(seconds)
            gaps = gaps[
                np.isfinite(gaps) & (gaps >= 0)
            ]

        output[account_id] = {
            "timestamps": seconds,
            "gaps": gaps,
        }

    return output


def load_dataset(name):
    config = VARIANTS[name]
    folder = CELINK_ROOT / config["folder"]

    if not folder.exists():
        raise FileNotFoundError(folder)

    x_test = load_pickle(folder / "x_test")
    y_test = np.asarray(
        load_pickle(folder / "y_test"),
        dtype=np.int64,
    )

    first_path = folder / config["first_file"]
    second_path = find_file(
        folder,
        config["second_files"],
    )

    first = load_timeline(first_path)
    second = load_timeline(second_path)

    pairs = [
        (decode_id(pair[0]), decode_id(pair[1]))
        for pair in x_test
    ]

    if len(pairs) != len(y_test):
        raise ValueError("x_test/y_test length mismatch")

    return {
        "name": name,
        "first_name": config["first"],
        "second_name": config["second"],
        "first": first,
        "second": second,
        "pairs": pairs,
        "labels": y_test,
    }


# ================================================================
# TEMPORAL FINGERPRINT EXTRACTION
# ================================================================

def log_gaps(gaps):
    return np.log1p(
        np.asarray(gaps, dtype=np.float64)
    )


def burstiness(gaps):
    gaps = np.asarray(gaps, dtype=np.float64)

    if len(gaps) < 2:
        return 0.0

    mean = np.mean(gaps)
    std = np.std(gaps)

    if mean + std == 0:
        return 0.0

    return float((std - mean) / (std + mean))


def temporal_profile(account):
    timestamps = account["timestamps"]
    gaps = account["gaps"]

    dt = pd.to_datetime(
        timestamps,
        unit="s",
        utc=True,
    )

    hours = (
        dt.hour.to_numpy()
        + dt.minute.to_numpy() / 60.0
        + dt.second.to_numpy() / 3600.0
    )

    weekdays = dt.day_of_week.to_numpy()

    hours = hours.astype(np.float64)
    weekdays = weekdays.astype(np.float64)

    return {
        "gaps": gaps,
        "log_gaps": log_gaps(gaps),
        "hours": hours,
        "weekdays": weekdays,
        "hours_sorted": np.sort(hours),
        "weekdays_sorted": np.sort(weekdays),
        "burstiness": burstiness(gaps),
        "event_count": len(timestamps),
    }


# ================================================================
# DISTANCE FUNCTIONS
# ================================================================

def ks_statistic_sorted(a, b):
    """
    Exact two-sample KS statistic for already-sorted arrays.
    Computes the same D statistic as scipy.stats.ks_2samp.
    """
    if len(a) == 0 or len(b) == 0:
        return np.inf

    values = np.concatenate((a, b))

    cdf_a = np.searchsorted(a, values, side="right") / len(a)
    cdf_b = np.searchsorted(b, values, side="right") / len(b)

    return float(np.max(np.abs(cdf_a - cdf_b)))

def distance(a, b, method):
    if len(a) == 0 or len(b) == 0:
        return np.inf

    if method == "ks":
        return float(
            ks_2samp(a, b).statistic
        )

    if method == "wasserstein":
        return float(
            wasserstein_distance(a, b)
        )

    if method == "energy":
        return float(
            energy_distance(a, b)
        )

    if method == "cvm":
        # CvM is unreliable for extremely small samples.
        if len(a) < 2 or len(b) < 2:
            return np.inf

        result = cramervonmises_2samp(a, b)

        if not np.isfinite(result.statistic):
            return np.inf

        return float(result.statistic)

    raise ValueError(method)


# ================================================================
# RETRIEVAL METRICS
# ================================================================

def average_precision(labels):
    positions = np.flatnonzero(labels == 1)

    if len(positions) == 0:
        return np.nan

    precisions = [
        rank / (position + 1)
        for rank, position in enumerate(positions, 1)
    ]

    return float(np.mean(precisions))


def evaluate_rankings(frame):
    query_results = []

    for query, group in frame.groupby(
        "query_id",
        sort=False,
    ):
        group = group.sort_values(
            ["score", "candidate_id"],
            ascending=[False, True],
            kind="mergesort",
        )

        labels = group["label"].to_numpy(dtype=int)

        if not np.any(labels == 1):
            continue

        positive_positions = np.flatnonzero(labels == 1)

        row = {
            "query_id": query,
            "candidate_count": len(group),
            "relevant_count": len(positive_positions),
            "AP": average_precision(labels),
            "P@1": float(labels[0] == 1),
            "RR": float(1 / (positive_positions[0] + 1)),
        }

        for k in TOP_K:
            row[f"P@{k}"] = float(
                np.sum(labels[:k]) / min(k, len(labels))
            )

        query_results.append(row)

    if not query_results:
        return {
            "queries": 0,
            "MAP": None,
            "P@1": None,
            "MRR": None,
        }

    q = pd.DataFrame(query_results)

    result = {
        "queries": int(len(q)),
        "MAP": float(q["AP"].mean()),
        "P@1": float(q["P@1"].mean()),
        "MRR": float(q["RR"].mean()),
        "mean_candidates": float(q["candidate_count"].mean()),
    }

    for k in TOP_K:
        result[f"P@{k}"] = float(q[f"P@{k}"].mean())

    return result


def save_rankings(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    frame.sort_values(
        ["query_id", "score", "candidate_id"],
        ascending=[True, False, True],
    ).to_csv(path, index=False)


# ================================================================
# EXPERIMENT A
# Labelled-pair temporal distribution matching
# ================================================================

def experiment_a(data, cohort_name, min_events):
    print("\n  EXPERIMENT A: LABELLED-PAIR MATCHING")

    first_profiles = {
        account_id: temporal_profile(account)
        for account_id, account in data["first"].items()
        if len(account["timestamps"]) >= min_events
    }

    second_profiles = {
        account_id: temporal_profile(account)
        for account_id, account in data["second"].items()
        if len(account["timestamps"]) >= min_events
    }

    pairs = []

    for (a, b), label in zip(
        data["pairs"],
        data["labels"],
    ):
        if a in first_profiles and b in second_profiles:
            pairs.append((a, b, int(label)))

    print(f"  Eligible labelled pairs: {len(pairs)}")

    results = []

    for transform in ("raw", "log"):
        for method in METHODS:
            rows = []

            for a, b, label in pairs:
                x = first_profiles[a][
                    "gaps" if transform == "raw" else "log_gaps"
                ]
                y = second_profiles[b][
                    "gaps" if transform == "raw" else "log_gaps"
                ]

                d = distance(x, y, method)

                if not np.isfinite(d):
                    continue

                rows.append({
                    "query_id": a,
                    "candidate_id": b,
                    "label": label,
                    "distance": d,
                    "score": -d,
                })

            if not rows:
                continue

            frame = pd.DataFrame(rows)
            metrics = evaluate_rankings(frame)

            result = {
                "experiment": "A_labelled_pairs",
                "dataset": data["name"],
                "cohort": cohort_name,
                "transform": transform,
                "method": method,
                **metrics,
            }

            results.append(result)

            out = (
                OUTPUT_ROOT
                / data["name"]
                / cohort_name
                / "experiment_a"
                / f"{transform}_{method}.csv"
            )

            save_rankings(frame, out)

            print(
                f"    {transform:3s} {method:11s} "
                f"MAP={metrics['MAP']} "
                f"P@1={metrics['P@1']} "
                f"queries={metrics['queries']}"
            )

    return results


# ================================================================
# EXPERIMENT B
# Full test-gallery retrieval
# ================================================================

def experiment_b(data, cohort_name, min_events):
    print("\n  EXPERIMENT B: FULL TEST-GALLERY RETRIEVAL")

    first_profiles = {
        account_id: temporal_profile(account)
        for account_id, account in data["first"].items()
        if len(account["timestamps"]) >= min_events
    }

    second_profiles = {
        account_id: temporal_profile(account)
        for account_id, account in data["second"].items()
        if len(account["timestamps"]) >= min_events
    }

    # The gallery consists of every second-platform account appearing
    # in the supplied CELink test pairs.
    gallery_ids = sorted({
        b for _, b in data["pairs"]
        if b in second_profiles
    })

    # Ground truth comes from the positive test pairs.
    positives = {}

    for (a, b), label in zip(
        data["pairs"],
        data["labels"],
    ):
        if label == 1:
            if a in first_profiles and b in second_profiles:
                positives.setdefault(a, set()).add(b)

    query_ids = sorted(
        a for a in positives
        if a in first_profiles
    )

    print(
        f"  Test gallery: {len(gallery_ids)} candidates | "
        f"queries: {len(query_ids)}"
    )

    results = []

    for transform in ("raw", "log"):
        for method in METHODS:
            rows = []

            for query_id in query_ids:
                x = first_profiles[query_id][
                    "gaps" if transform == "raw" else "log_gaps"
                ]

                for candidate_id in gallery_ids:
                    y = second_profiles[candidate_id][
                        "gaps" if transform == "raw" else "log_gaps"
                    ]

                    d = distance(x, y, method)

                    if not np.isfinite(d):
                        continue

                    rows.append({
                        "query_id": query_id,
                        "candidate_id": candidate_id,
                        "label": int(
                            candidate_id in positives[query_id]
                        ),
                        "distance": d,
                        "score": -d,
                    })

            if not rows:
                continue

            frame = pd.DataFrame(rows)
            metrics = evaluate_rankings(frame)

            result = {
                "experiment": "B_full_test_gallery",
                "dataset": data["name"],
                "cohort": cohort_name,
                "transform": transform,
                "method": method,
                "gallery_size": len(gallery_ids),
                "ground_truth": (
                    "Positive matches from CELink test labels; "
                    "other gallery accounts treated as non-relevant"
                ),
                **metrics,
            }

            results.append(result)

            out = (
                OUTPUT_ROOT
                / data["name"]
                / cohort_name
                / "experiment_b"
                / f"{transform}_{method}.csv"
            )

            save_rankings(frame, out)

            print(
                f"    {transform:3s} {method:11s} "
                f"MAP={metrics['MAP']} "
                f"P@1={metrics['P@1']} "
                f"MRR={metrics['MRR']} "
                f"queries={metrics['queries']}"
            )

    return results


# ================================================================
# EXPERIMENT C
# Enriched temporal fingerprint fusion
# ================================================================

def normalized_rank_fusion(candidate_distances):
    """
    Convert each feature's candidate distances into normalized ranks.
    Lower distance is better.

    The final score is the negative mean normalized rank.
    This avoids directly adding distances with different units.
    """
    if not candidate_distances:
        return {}

    valid = {
        candidate: values
        for candidate, values in candidate_distances.items()
        if all(np.isfinite(v) for v in values.values())
    }

    if not valid:
        return {}

    feature_names = list(
        next(iter(valid.values())).keys()
    )

    ranks = {
        candidate: []
        for candidate in valid
    }

    for feature in feature_names:
        ordered = sorted(
            valid,
            key=lambda candidate: (
                valid[candidate][feature],
                candidate,
            ),
        )

        n = len(ordered)

        if n == 1:
            ranks[ordered[0]].append(0.0)
            continue

        for position, candidate in enumerate(ordered):
            ranks[candidate].append(
                position / (n - 1)
            )

    return {
        candidate: -float(np.mean(values))
        for candidate, values in ranks.items()
    }


def experiment_c(data, cohort_name, min_events):
    print("\n  EXPERIMENT C: ENRICHED TEMPORAL FINGERPRINTS")

    first_profiles = {
        account_id: temporal_profile(account)
        for account_id, account in data["first"].items()
        if len(account["timestamps"]) >= min_events
    }

    second_profiles = {
        account_id: temporal_profile(account)
        for account_id, account in data["second"].items()
        if len(account["timestamps"]) >= min_events
    }

    gallery_ids = sorted({
        b for _, b in data["pairs"]
        if b in second_profiles
    })

    positives = {}

    for (a, b), label in zip(
        data["pairs"],
        data["labels"],
    ):
        if label == 1 and a in first_profiles and b in second_profiles:
            positives.setdefault(a, set()).add(b)

    query_ids = sorted(positives)

    # Feature distances:
    # 1. Raw inter-event gap Wasserstein
    # 2. Log inter-event gap Wasserstein
    # 3. Hour-of-day KS
    # 4. Weekday KS
    # 5. Burstiness absolute difference
    #
    # Distances are fused by normalized candidate rank, not raw addition.

    rows = []

    for query_id in query_ids:
        query = first_profiles[query_id]
        candidate_distances = {}

        for candidate_id in gallery_ids:
            candidate = second_profiles[candidate_id]

            values = {
                "gap_raw_wasserstein": distance(
                    query["gaps"],
                    candidate["gaps"],
                    "wasserstein",
                ),
                "gap_log_wasserstein": distance(
                    query["log_gaps"],
                    candidate["log_gaps"],
                    "wasserstein",
                ),
                "hour_ks": ks_statistic_sorted(
                    query["hours_sorted"],
                    candidate["hours_sorted"],
                ),
                "weekday_ks": ks_statistic_sorted(
                    query["weekdays_sorted"],
                    candidate["weekdays_sorted"],
                ),
                "burstiness": abs(
                    query["burstiness"]
                    - candidate["burstiness"]
                ),
            }

            candidate_distances[candidate_id] = values

        fused_scores = normalized_rank_fusion(
            candidate_distances
        )

        for candidate_id, score in fused_scores.items():
            values = candidate_distances[candidate_id]

            rows.append({
                "query_id": query_id,
                "candidate_id": candidate_id,
                "label": int(
                    candidate_id in positives[query_id]
                ),
                "score": score,
                **values,
            })

    if not rows:
        print("  No valid enriched rankings.")
        return []

    frame = pd.DataFrame(rows)
    metrics = evaluate_rankings(frame)

    result = {
        "experiment": "C_enriched_temporal_fusion",
        "dataset": data["name"],
        "cohort": cohort_name,
        "gallery_size": len(gallery_ids),
        "features": [
            "gap_raw_wasserstein",
            "gap_log_wasserstein",
            "hour_ks",
            "weekday_ks",
            "burstiness",
        ],
        **metrics,
    }

    out = (
        OUTPUT_ROOT
        / data["name"]
        / cohort_name
        / "experiment_c"
        / "enriched_rankings.csv"
    )

    save_rankings(frame, out)

    print(
        f"  Enriched fusion: "
        f"MAP={metrics['MAP']} "
        f"P@1={metrics['P@1']} "
        f"MRR={metrics['MRR']} "
        f"queries={metrics['queries']}"
    )

    return [result]


# ================================================================
# MAIN
# ================================================================

def run_variant(name):
    print("\n" + "=" * 78)
    print(f"CELINK TEMPORAL EXPERIMENTS: {name}")
    print("=" * 78)

    data = load_dataset(name)

    print(
        f"Test pairs: {len(data['pairs'])} | "
        f"first accounts: {len(data['first'])} | "
        f"second accounts: {len(data['second'])}"
    )

    results = []

    for cohort_name, min_events in COHORTS.items():
        print("\n" + "-" * 70)
        print(
            f"COHORT: {cohort_name} "
            f"(minimum {min_events} events)"
        )
        print("-" * 70)

        results.extend(
            experiment_a(data, cohort_name, min_events)
        )

        results.extend(
            experiment_b(data, cohort_name, min_events)
        )

        results.extend(
            experiment_c(data, cohort_name, min_events)
        )

    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "summary.json").open("w") as f:
        json.dump(results, f, indent=2)

    if results:
        pd.DataFrame(results).to_csv(
            output_dir / "summary.csv",
            index=False,
        )

    return results


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    all_results = []

    for name in (
        "flickr_yelp",
        "foursquare_twitter",
    ):
        all_results.extend(run_variant(name))

    if not all_results:
        print("No results generated.")
        return

    combined = pd.DataFrame(all_results)

    combined_path = OUTPUT_ROOT / "combined_summary.csv"
    combined.to_csv(combined_path, index=False)

    print("\n" + "=" * 78)
    print("ALL EXPERIMENTS")
    print("=" * 78)

    columns = [
        "dataset",
        "experiment",
        "cohort",
        "method",
        "transform",
        "gallery_size",
        "MAP",
        "P@1",
        "MRR",
        "queries",
    ]

    available = [
        column for column in columns
        if column in combined.columns
    ]

    print(
        combined[available].to_string(index=False)
    )

    print(f"\nSaved combined results: {combined_path}")


if __name__ == "__main__":
    main()
