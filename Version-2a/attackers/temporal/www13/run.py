
#!/usr/bin/env python3
"""WWW13 Flickr-Yelp daily temporal fingerprint retrieval experiment."""

import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/external/www13"
OUTPUT = ROOT / "results/temporal/www13"

SEED = 42
MIN_WINDOW_DAYS = 10

COHORTS = {
    "exploratory": 3,
    "primary": 5,
    "strict": 10,
}

REPRESENTATIONS = ("binary", "relative_frequency")
SIMILARITIES = ("cosine", "jaccard", "pearson", "spearman")


def parse_yelp_date(value):
    if not value:
        return None

    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%Y %H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass

    return None


def load_events():
    """Load daily event counts for each account."""

    events = {
        "flickr": defaultdict(lambda: defaultdict(int)),
        "yelp": defaultdict(lambda: defaultdict(int)),
    }

    paths = {
        "flickr": DATA / "flickr_events.jsonl.gz",
        "yelp": DATA / "yelp_events.jsonl.gz",
    }

    for platform, path in paths.items():
        print(f"Loading {platform}: {path}")

        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                account = record["account_id"]

                if platform == "flickr":
                    value = record.get("event_date_utc")
                    try:
                        day = datetime.strptime(
                            value, "%Y-%m-%d"
                        ).date() if value else None
                    except ValueError:
                        day = None
                else:
                    day = parse_yelp_date(record.get("date"))

                if day is not None:
                    events[platform][account][day] += 1

    print(
        "Loaded accounts:",
        f"Flickr={len(events['flickr']):,}",
        f"Yelp={len(events['yelp']):,}",
    )

    return events


def load_linked_pairs():
    """Read linked pairs with their shared-window activity audit."""

    path = DATA / "shared_activity_audit.csv"
    pairs = []

    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pairs.append({
                "flickr_id": row["flickr_id"],
                "yelp_id": row["yelp_id"],
                "window_days": int(row["window_days"]),
                "flickr_days": int(row["flickr_active_days"]),
                "yelp_days": int(row["yelp_active_days"]),
                "common_days": int(row["common_active_days"]),
            })

    return pairs


def split_identities(pairs):
    """Identity-disjoint 70/15/15 split."""

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(pairs))

    n = len(indices)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    return {
        "train": [pairs[i] for i in indices[:train_end]],
        "validation": [
            pairs[i] for i in indices[train_end:validation_end]
        ],
        "test": [pairs[i] for i in indices[validation_end:]],
    }


def get_window(activity_a, activity_b):
    if not activity_a or not activity_b:
        return None

    start = max(min(activity_a), min(activity_b))
    end = min(max(activity_a), max(activity_b))

    if start > end:
        return None

    return start, end


def daily_vectors(activity_a, activity_b, start, end):
    """Construct aligned daily vectors over a shared observation window."""

    days = []
    current = start

    while current <= end:
        days.append(current)
        current += timedelta(days=1)

    a = np.array(
        [activity_a.get(day, 0) for day in days],
        dtype=np.float64,
    )
    b = np.array(
        [activity_b.get(day, 0) for day in days],
        dtype=np.float64,
    )

    return a, b


def similarity(a, b, method, representation):
    if representation == "binary":
        a = (a > 0).astype(np.float64)
        b = (b > 0).astype(np.float64)
    else:
        a = a / a.sum()
        b = b / b.sum()

    if method == "cosine":
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denominator) if denominator else 0.0

    if method == "jaccard":
        intersection = np.logical_and(a > 0, b > 0).sum()
        union = np.logical_or(a > 0, b > 0).sum()
        return float(intersection / union) if union else 0.0

    if method == "pearson":
        if np.std(a) == 0 or np.std(b) == 0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    if method == "spearman":
        ra = rankdata(a)
        rb = rankdata(b)

        if np.std(ra) == 0 or np.std(rb) == 0:
            return 0.0

        return float(np.corrcoef(ra, rb)[0, 1])

    raise ValueError(f"Unknown similarity: {method}")


def random_baseline(candidate_count):
    """Expected retrieval metrics under a uniformly random ranking."""

    n = candidate_count
    harmonic = sum(1.0 / k for k in range(1, n + 1))

    return {
        "precision_at_1": 1.0 / n,
        "precision_at_5": min(5, n) / (5.0 * n),
        "recall_at_5": min(5, n) / n,
        "mrr": harmonic / n,
        "map": harmonic / n,
    }


def ranking_metrics(scores, positive_index):
    """Tie-aware retrieval metrics for one relevant candidate."""

    positive_score = scores[positive_index]

    better = sum(score > positive_score for score in scores)
    tied = sum(score == positive_score for score in scores)

    first_rank = better + 1
    last_rank = better + tied

    expected_rr = sum(
        1.0 / rank
        for rank in range(first_rank, last_rank + 1)
    ) / tied

    top5_probability = max(
        0, min(5, last_rank) - first_rank + 1
    ) / tied

    return {
        "precision_at_1": (
            1.0 / tied if first_rank == 1 else 0.0
        ),
        "precision_at_5": top5_probability / 5.0,
        "recall_at_5": top5_probability,
        "mrr": expected_rr,
        "map": expected_rr,
        "positive_rank_best": first_rank,
        "positive_rank_worst": last_rank,
        "tie_size": tied,
        "candidate_count": len(scores),
    }


def compare_accounts(
    query_id,
    candidate_id,
    query_platform,
    candidate_platform,
    events,
    min_active_days,
):
    """Return pairwise similarity scores, or None if ineligible."""

    query_activity = events[query_platform].get(query_id, {})
    candidate_activity = events[candidate_platform].get(
        candidate_id, {}
    )

    window = get_window(query_activity, candidate_activity)

    if window is None:
        return None

    start, end = window
    window_days = (end - start).days + 1

    if window_days < MIN_WINDOW_DAYS:
        return None

    a, b = daily_vectors(
        query_activity, candidate_activity, start, end
    )

    if np.count_nonzero(a) < min_active_days:
        return None

    if np.count_nonzero(b) < min_active_days:
        return None

    scores = {}

    for representation in REPRESENTATIONS:
        methods = SIMILARITIES

        for method in methods:
            if method == "jaccard" and representation != "binary":
                continue

            key = f"{representation}__{method}"
            scores[key] = similarity(
                a.copy(), b.copy(), method, representation
            )

    return scores


def evaluate_direction(
    split_pairs,
    events,
    min_active_days,
    query_platform,
    candidate_platform,
):
    """Evaluate retrieval against the split's eligible candidate gallery."""

    queries = [
        pair["flickr_id"]
        if query_platform == "flickr"
        else pair["yelp_id"]
        for pair in split_pairs
    ]

    gallery = [
        pair["yelp_id"]
        if candidate_platform == "yelp"
        else pair["flickr_id"]
        for pair in split_pairs
    ]

    positive_map = {
        (
            pair["flickr_id"]
            if query_platform == "flickr"
            else pair["yelp_id"]
        ): (
            pair["yelp_id"]
            if candidate_platform == "yelp"
            else pair["flickr_id"]
        )
        for pair in split_pairs
    }

    method_results = defaultdict(list)
    query_details = []

    for query_id in queries:
        positive_id = positive_map[query_id]
        candidate_scores = []

        for candidate_id in gallery:
            scores = compare_accounts(
                query_id,
                candidate_id,
                query_platform,
                candidate_platform,
                events,
                min_active_days,
            )

            if scores is None:
                continue

            candidate_scores.append((candidate_id, scores))

        candidate_ids = [item[0] for item in candidate_scores]

        if positive_id not in candidate_ids:
            raise RuntimeError(
                f"Ground-truth candidate {positive_id} was excluded "
                f"for query {query_id}. Check cohort eligibility."
            )

        positive_index = candidate_ids.index(positive_id)

        for method in candidate_scores[0][1]:
            scores = [item[1][method] for item in candidate_scores]
            metrics = ranking_metrics(scores, positive_index)
            method_results[method].append(metrics)

            query_details.append({
                "query_id": query_id,
                "positive_id": positive_id,
                "method": method,
                **metrics,
            })

    summary = {}

    for method, rows in method_results.items():
        keys = (
            "precision_at_1",
            "precision_at_5",
            "recall_at_5",
            "mrr",
            "map",
        )

        summary[method] = {
            key: float(np.mean([row[key] for row in rows]))
            for key in keys
        }

        summary[method]["queries"] = len(rows)
        summary[method]["mean_candidates"] = float(
            np.mean([row["candidate_count"] for row in rows])
        )

        summary[method]["random_baseline"] = {
            key: float(np.mean([
                random_baseline(row["candidate_count"])[key]
                for row in rows
            ]))
            for key in keys
        }

    return summary, query_details


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    events = load_events()
    all_pairs = load_linked_pairs()

    results = {
        "dataset": "WWW13 Flickr-Yelp",
        "seed": SEED,
        "split_strategy": "identity_disjoint_70_15_15",
        "minimum_shared_window_days": MIN_WINDOW_DAYS,
        "cohorts": {},
    }

    detail_rows = []

    for cohort_name, minimum in COHORTS.items():
        eligible = [
            pair for pair in all_pairs
            if pair["window_days"] >= MIN_WINDOW_DAYS
            and pair["flickr_days"] >= minimum
            and pair["yelp_days"] >= minimum
        ]

        # The mapping must be one-to-one for this retrieval protocol.
        if len({p["flickr_id"] for p in eligible}) != len(eligible):
            raise ValueError("Duplicate Flickr identities in cohort.")

        if len({p["yelp_id"] for p in eligible}) != len(eligible):
            raise ValueError("Duplicate Yelp identities in cohort.")

        print(
            f"\n=== {cohort_name.upper()} COHORT: "
            f"{len(eligible)} identities ==="
        )

        if len(eligible) < 10:
            print("Too few identities; skipping.")
            continue

        splits = split_identities(eligible)
        cohort_result = {
            "identity_count": len(eligible),
            "minimum_active_days_per_platform": minimum,
            "split_identity_counts": {
                name: len(rows) for name, rows in splits.items()
            },
            "directions": {},
        }

        for split_name, split_pairs in splits.items():
            cohort_result["directions"][split_name] = {}

            for query_platform, candidate_platform in (
                ("flickr", "yelp"),
                ("yelp", "flickr"),
            ):
                direction = f"{query_platform}_to_{candidate_platform}"

                summary, details = evaluate_direction(
                    split_pairs,
                    events,
                    minimum,
                    query_platform,
                    candidate_platform,
                )

                cohort_result["directions"][split_name][direction] = (
                    summary
                )

                for row in details:
                    detail_rows.append({
                        "cohort": cohort_name,
                        "split": split_name,
                        "direction": direction,
                        **row,
                    })

                if split_name in ("validation", "test"):
                    print(f"\n{split_name} / {direction}")

                    for method, metrics in summary.items():
                        print(
                            f"  {method:32s} "
                            f"P@1={metrics['precision_at_1']:.4f} "
                            f"P@5={metrics['precision_at_5']:.4f} "
                            f"MRR={metrics['mrr']:.4f} "
                            f"MAP={metrics['map']:.4f} "
                            f"N={metrics['mean_candidates']:.1f}"
                        )

        results["cohorts"][cohort_name] = cohort_result

    with (OUTPUT / "retrieval_results.json").open("w") as f:
        json.dump(results, f, indent=2)

    detail_path = OUTPUT / "query_results.csv"

    if detail_rows:
        with detail_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(detail_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(detail_rows)

    print("\n======================================")
    print("WWW13 EXPERIMENT COMPLETE")
    print(f"Results: {OUTPUT}")
    print("  retrieval_results.json")
    print("  query_results.csv")
    print("======================================")


if __name__ == "__main__":
    run()
