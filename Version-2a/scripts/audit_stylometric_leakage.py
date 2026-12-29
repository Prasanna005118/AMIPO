
from pathlib import Path
import json
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as pat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_registry import get_dataset

BATCH_SIZE = 8192
VALID_SPLITS = {"train", "validation", "test"}

METADATA_COLUMNS = {
    "pair_id",
    "record_id",
    "split",
    "same_author",
    "label",
    "author_a",
    "author_b",
    "comparison_type",
    "source_shard",
    "source_row",
    "fandoms",
}


def initialize_stats(feature_count):
    return {
        "count": 0,
        "sum": np.zeros(feature_count, dtype=np.float64),
        "sum_sq": np.zeros(feature_count, dtype=np.float64),
    }


def calculate_correlation(stats, sum_xy, sum_y, sum_y_sq):
    n = stats["count"]

    if n < 2:
        return np.full(len(sum_xy), np.nan)

    sum_x = stats["sum"]
    sum_x_sq = stats["sum_sq"]

    covariance = sum_xy - (sum_x * sum_y / n)
    variance_x = sum_x_sq - (sum_x ** 2 / n)
    variance_y = sum_y_sq - (sum_y ** 2 / n)

    denominator = np.sqrt(
        np.maximum(variance_x, 0)
        * max(variance_y, 0)
    )

    return np.divide(
        covariance,
        denominator,
        out=np.full(len(sum_xy), np.nan),
        where=denominator > 0,
    )


def calculate_drift(train, other):
    n1 = train["count"]
    n2 = other["count"]

    if n1 == 0 or n2 == 0:
        raise ValueError(
            "Cannot calculate drift: one of the compared groups is empty."
        )

    mean1 = train["sum"] / n1
    mean2 = other["sum"] / n2

    var1 = np.maximum(
        train["sum_sq"] / n1 - mean1 ** 2,
        0,
    )
    var2 = np.maximum(
        other["sum_sq"] / n2 - mean2 ** 2,
        0,
    )

    std1 = np.sqrt(var1)
    std2 = np.sqrt(var2)

    pooled_std = np.sqrt((var1 + var2) / 2)

    smd = np.divide(
        np.abs(mean2 - mean1),
        pooled_std,
        out=np.zeros_like(mean1),
        where=pooled_std > 1e-12,
    )

    std_ratio = np.divide(
        std2,
        std1,
        out=np.full_like(std1, np.inf),
        where=std1 > 1e-12,
    )

    return smd, std_ratio


def top_features(values, feature_names, limit=20):
    valid = np.isfinite(values)
    indices = np.flatnonzero(valid)

    indices = sorted(
        indices,
        key=lambda i: abs(values[i]),
        reverse=True,
    )[:limit]

    return [
        {
            "feature": feature_names[i],
            "value": float(values[i]),
        }
        for i in indices
    ]


def initialize_duplicate_database(path):
    connection = sqlite3.connect(path)

    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")

    connection.execute("""
        CREATE TABLE feature_vectors (
            vector_hash TEXT PRIMARY KEY,
            label INTEGER,
            first_split TEXT,
            occurrences INTEGER,
            label_conflict INTEGER,
            split_conflict INTEGER
        )
    """)

    return connection


def audit_dataset(name, temp_dir):
    config = get_dataset(name)
    parquet = pq.ParquetFile(config.feature_file)
    schema = parquet.schema_arrow

    feature_columns = [
        field.name
        for field in schema
        if field.name not in METADATA_COLUMNS
        and field.name not in {
            config.label_column,
            config.split_column,
        }
        and (
            pat.is_integer(field.type)
            or pat.is_floating(field.type)
        )
    ]

    feature_count = len(feature_columns)

    print("\n" + "=" * 70)
    print(f"STATISTICAL LEAKAGE AUDIT: {config.name}")
    print("=" * 70)
    print("Rows:", f"{parquet.metadata.num_rows:,}")
    print("Features:", feature_count)

    split_stats = {
        split: initialize_stats(feature_count)
        for split in VALID_SPLITS
    }

    # Additional statistics separated by class label.
    conditional_stats = {
        split: {
            label: initialize_stats(feature_count)
            for label in (0, 1)
        }
        for split in VALID_SPLITS
    }

    sum_xy = np.zeros(feature_count, dtype=np.float64)
    sum_y = 0.0
    sum_y_sq = 0.0

    duplicate_db = Path(temp_dir) / f"{name}_vectors.sqlite"
    connection = initialize_duplicate_database(duplicate_db)

    total_rows = 0
    ignored_rows = 0

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=feature_columns + [
            config.label_column,
            config.split_column,
        ],
        use_threads=True,
    ):
        frame = batch.to_pandas()
        total_rows += len(frame)

        # Retain only the official train/validation/test partitions.
        usable = frame[config.split_column].isin(VALID_SPLITS)

        ignored_rows += int((~usable).sum())
        frame = frame.loc[usable]

        if frame.empty:
            continue

        values = frame[feature_columns].to_numpy(
            dtype=np.float64,
            copy=False,
        )

        labels = frame[config.label_column].to_numpy(
            dtype=np.float64,
        )

        splits = frame[config.split_column].to_numpy()

        if not np.isfinite(values).all():
            raise ValueError("Non-finite features encountered.")

        if not np.isfinite(labels).all():
            raise ValueError("Non-finite labels encountered.")

        # Accumulate statistics separately for each split and class.
        for split in VALID_SPLITS:
            mask = splits == split

            if not mask.any():
                continue

            subset = values[mask]
            subset_labels = labels[mask]

            stats = split_stats[split]

            stats["count"] += len(subset)
            stats["sum"] += subset.sum(axis=0)
            stats["sum_sq"] += np.square(subset).sum(axis=0)

            for label in (0, 1):
                class_mask = subset_labels == label

                if not class_mask.any():
                    continue

                class_values = subset[class_mask]
                class_stats = conditional_stats[split][label]

                class_stats["count"] += len(class_values)
                class_stats["sum"] += class_values.sum(axis=0)
                class_stats["sum_sq"] += np.square(
                    class_values
                ).sum(axis=0)

            # Feature-label correlation is calculated on TRAIN only.
            if split == "train":
                sum_xy += (
                    subset * subset_labels[:, None]
                ).sum(axis=0)

                sum_y += subset_labels.sum()
                sum_y_sq += np.square(subset_labels).sum()

        # Hash feature vectors to identify duplicate candidates.
        hashes = pd.util.hash_pandas_object(
            frame[feature_columns],
            index=False,
        ).to_numpy(dtype=np.uint64)

        hash_records = [
            (
                f"{int(vector_hash):016x}",
                int(label),
                str(split),
                1,
                0,
                0,
            )
            for vector_hash, label, split in zip(
                hashes,
                labels,
                splits,
            )
        ]

        connection.executemany("""
            INSERT INTO feature_vectors VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(vector_hash) DO UPDATE SET
                occurrences = occurrences + 1,
                label_conflict = MAX(
                    label_conflict,
                    feature_vectors.label != excluded.label
                ),
                split_conflict = MAX(
                    split_conflict,
                    feature_vectors.first_split != excluded.first_split
                )
        """, hash_records)

        del frame, values, labels, hashes

    connection.commit()

    # Training feature-label correlation.
    correlation = calculate_correlation(
        split_stats["train"],
        sum_xy,
        sum_y,
        sum_y_sq,
    )

    correlation_results = top_features(
        correlation,
        feature_columns,
    )

    high_correlation = [
        feature_columns[i]
        for i, value in enumerate(correlation)
        if np.isfinite(value) and abs(value) >= 0.90
    ]

    # Overall distribution drift across splits.
    drift_results = {}

    for split in ("validation", "test"):
        smd, std_ratio = calculate_drift(
            split_stats["train"],
            split_stats[split],
        )

        drift_results[split] = {
            "top_standardized_mean_differences": top_features(
                smd,
                feature_columns,
            ),
            "large_mean_shifts": [
                feature_columns[i]
                for i, value in enumerate(smd)
                if value >= 0.5
            ],
            "large_variance_shifts": [
                {
                    "feature": feature_columns[i],
                    "std_ratio": float(std_ratio[i]),
                }
                for i in range(feature_count)
                if std_ratio[i] > 2.0
                or std_ratio[i] < 0.5
            ],
        }

    # Class-conditional distribution drift.
    conditional_drift = {}

    for label in (0, 1):
        conditional_drift[label] = {}

        train_stats = conditional_stats["train"][label]

        for split in ("validation", "test"):
            other_stats = conditional_stats[split][label]

            smd, std_ratio = calculate_drift(
                train_stats,
                other_stats,
            )

            conditional_drift[label][split] = {
                "train_count": train_stats["count"],
                "comparison_count": other_stats["count"],
                "features_smd_ge_0_5": int(
                    (smd >= 0.5).sum()
                ),
                "features_std_ratio_outside_0_5_2": int(
                    (
                        (std_ratio > 2.0)
                        | (std_ratio < 0.5)
                    ).sum()
                ),
                "top_smd_features": top_features(
                    smd,
                    feature_columns,
                    limit=10,
                ),
            }

    # Duplicate vector statistics.
    duplicate_stats = connection.execute("""
        SELECT
            COUNT(*),
            COALESCE(SUM(occurrences - 1), 0),
            COALESCE(SUM(label_conflict), 0),
            COALESCE(SUM(split_conflict), 0)
        FROM feature_vectors
        WHERE occurrences > 1
    """).fetchone()

    duplicate_count, extra_occurrences, label_conflicts, split_conflicts = (
        duplicate_stats
    )

    print("\n--- Training feature-label correlation ---")
    print("Features with |correlation| >= 0.90:", len(high_correlation))

    for item in correlation_results:
        print(
            f"{item['feature']:45} "
            f"r={item['value']:+.5f}"
        )

    print("\n--- Overall train-validation/test distribution shifts ---")

    for split, result in drift_results.items():
        print(f"\n{split.upper()}")
        print(
            "Features with standardized mean difference >= 0.5:",
            len(result["large_mean_shifts"]),
        )
        print(
            "Features with standard deviation ratio outside [0.5, 2]:",
            len(result["large_variance_shifts"]),
        )

        for item in result["top_standardized_mean_differences"][:10]:
            print(
                f"{item['feature']:45} "
                f"SMD={item['value']:.5f}"
            )

    print("\n--- Class-conditional distribution shifts ---")

    for label in (0, 1):
        print(f"\nLABEL {label}")

        for split in ("validation", "test"):
            result = conditional_drift[label][split]

            print(f"  {split.upper()}")
            print(
                "    Train/comparison counts:",
                result["train_count"],
                "/",
                result["comparison_count"],
            )
            print(
                "    Features with SMD >= 0.5:",
                result["features_smd_ge_0_5"],
            )
            print(
                "    Features with std ratio outside [0.5, 2]:",
                result["features_std_ratio_outside_0_5_2"],
            )

            for item in result["top_smd_features"][:5]:
                print(
                    f"    {item['feature']:45} "
                    f"SMD={item['value']:.5f}"
                )

    print("\n--- Duplicate feature vectors ---")
    print("Duplicate vector hashes:", duplicate_count)
    print("Extra occurrences:", extra_occurrences)
    print("Hashes with conflicting labels:", label_conflicts)
    print("Hashes appearing across splits:", split_conflicts)

    report = {
        "dataset": config.name,
        "rows_scanned": total_rows,
        "ignored_rows": ignored_rows,
        "feature_count": feature_count,
        "train_rows": split_stats["train"]["count"],
        "validation_rows": split_stats["validation"]["count"],
        "test_rows": split_stats["test"]["count"],
        "top_train_label_correlations": correlation_results,
        "features_correlation_at_least_0_90": high_correlation,
        "distribution_drift": drift_results,
        "class_conditional_drift": conditional_drift,
        "duplicate_vectors": {
            "duplicate_hashes": duplicate_count,
            "extra_occurrences": extra_occurrences,
            "conflicting_label_hashes": label_conflicts,
            "cross_split_hashes": split_conflicts,
            "hash_method": "pandas_hash_pandas_object_64bit",
        },
    }

    connection.close()

    return report


def main():
    reports = []

    with tempfile.TemporaryDirectory(
        prefix="amipo_pan20_drift_"
    ) as temp_dir:

        # PAN20 only: avoid rescanning the large Discord dataset.
        reports.append(audit_dataset("pan20", temp_dir))

    output_dir = PROJECT_ROOT / "results" / "audits"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Separate output so the existing combined audit is preserved.
    output_path = (
        output_dir / "pan20_class_conditional_drift.json"
    )

    output_path.write_text(
        json.dumps(reports, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("PAN20 CLASS-CONDITIONAL AUDIT COMPLETED")
    print("Report:", output_path)


if __name__ == "__main__":
    main()
