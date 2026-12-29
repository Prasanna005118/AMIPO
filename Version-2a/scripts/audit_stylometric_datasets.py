
from collections import Counter, defaultdict
from pathlib import Path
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
}


def audit_dataset(name, temp_dir):
    config = get_dataset(name)
    parquet = pq.ParquetFile(config.feature_file)
    schema = parquet.schema_arrow
    columns = schema.names

    feature_columns = [
        field.name
        for field in schema
        if field.name not in METADATA_COLUMNS
        and (
            pat.is_integer(field.type)
            or pat.is_floating(field.type)
        )
    ]

    print("\n" + "=" * 65)
    print(f"DATASET: {config.name}")
    print("=" * 65)
    print("Rows:", parquet.metadata.num_rows)
    print("Total columns:", len(columns))
    print("Numeric features:", len(feature_columns))
    print("Label:", config.label_column)
    print("Split:", config.split_column)

    required = {
        config.label_column,
        config.split_column,
        "pair_id",
    }

    if name == "pan20":
        required.update({"author_a", "author_b"})

    if name == "discord":
        required.update({"record_id", "comparison_type"})

    missing = required - set(columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    feature_count = len(feature_columns)

    missing_counts = np.zeros(feature_count, dtype=np.int64)
    nonfinite_counts = np.zeros(feature_count, dtype=np.int64)

    minimums = np.full(feature_count, np.inf)
    maximums = np.full(feature_count, -np.inf)

    label_match = np.ones(feature_count, dtype=bool)
    inverse_label_match = np.ones(feature_count, dtype=bool)

    split_counts = Counter()
    label_counts = defaultdict(Counter)
    comparison_counts = defaultdict(Counter)

    author_sets = defaultdict(set)

    database_path = Path(temp_dir) / f"{name}.sqlite"
    connection = sqlite3.connect(database_path)

    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")

    connection.execute("""
        CREATE TABLE pair_ids (
            pair_id TEXT PRIMARY KEY,
            first_split TEXT,
            occurrences INTEGER DEFAULT 1,
            split_conflict INTEGER DEFAULT 0
        )
    """)

    if name == "discord":
        connection.execute("""
            CREATE TABLE record_splits (
                record_id TEXT,
                split TEXT,
                PRIMARY KEY (record_id, split)
            )
        """)

    total_rows = 0
    usable_rows = 0
    invalid_labels = 0
    missing_pair_ids = 0

    read_columns = list(dict.fromkeys(
        feature_columns
        + list(required)
        + (["comparison_type"] if name == "discord" else [])
    ))

    for batch in parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=read_columns,
        use_threads=True,
    ):
        frame = batch.to_pandas()
        total_rows += len(frame)

        labels = frame[config.label_column]

        if labels.isna().any():
            invalid_labels += int(labels.isna().sum())
            continue

        label_values = set(labels.unique())

        if not label_values.issubset({0, 1, False, True}):
            invalid_labels += len(frame)
            continue

        labels = labels.astype(np.int8).to_numpy()
        splits = frame[config.split_column].astype(str).to_numpy()

        for split, label in zip(splits, labels):
            split_counts[split] += 1
            label_counts[split][int(label)] += 1

        usable_rows += len(frame)

        if name == "discord":
            for split, comparison, label in zip(
                splits,
                frame["comparison_type"],
                labels,
            ):
                comparison_counts[(split, str(comparison))][int(label)] += 1

            records = [
                (str(record_id), str(split))
                for record_id, split in zip(
                    frame["record_id"],
                    splits,
                )
                if pd.notna(record_id)
            ]

            connection.executemany(
                "INSERT OR IGNORE INTO record_splits VALUES (?, ?)",
                records,
            )

        if name == "pan20":
            for split, author_a, author_b in zip(
                splits,
                frame["author_a"],
                frame["author_b"],
            ):
                if split in {"train", "validation", "test"}:
                    if pd.notna(author_a):
                        author_sets[split].add(str(author_a))
                    if pd.notna(author_b):
                        author_sets[split].add(str(author_b))

        pair_ids = frame["pair_id"]
        missing_pair_ids += int(pair_ids.isna().sum())

        pair_records = [
            (str(pair_id), str(split))
            for pair_id, split in zip(pair_ids, splits)
            if pd.notna(pair_id)
        ]

        connection.executemany("""
            INSERT INTO pair_ids (
                pair_id, first_split, occurrences, split_conflict
            )
            VALUES (?, ?, 1, 0)
            ON CONFLICT(pair_id) DO UPDATE SET
                occurrences = occurrences + 1,
                split_conflict = MAX(
                    split_conflict,
                    first_split != excluded.first_split
                )
        """, pair_records)

        values = frame[feature_columns].to_numpy(
            dtype=np.float64,
            copy=False,
        )

        finite = np.isfinite(values)

        missing_counts += np.isnan(values).sum(axis=0)
        nonfinite_counts += (~finite).sum(axis=0)

        valid_values = np.where(finite, values, np.nan)

        with np.errstate(all="ignore"):
            batch_min = np.nanmin(valid_values, axis=0)
            batch_max = np.nanmax(valid_values, axis=0)

        minimums = np.minimum(minimums, batch_min)
        maximums = np.maximum(maximums, batch_max)

        label_match &= np.all(values == labels[:, None], axis=0)
        inverse_label_match &= np.all(
            values == (1 - labels)[:, None],
            axis=0,
        )

        del frame, values, finite, valid_values

    connection.commit()

    duplicate_pairs = connection.execute("""
        SELECT COUNT(*), COALESCE(SUM(occurrences - 1), 0)
        FROM pair_ids
        WHERE occurrences > 1
    """).fetchone()

    conflicting_pairs = connection.execute("""
        SELECT COUNT(*)
        FROM pair_ids
        WHERE split_conflict = 1
    """).fetchone()[0]

    print("\n--- Row and label integrity ---")
    print("Rows scanned:", f"{total_rows:,}")
    print("Rows with valid binary labels:", f"{usable_rows:,}")
    print("Invalid labels:", invalid_labels)
    print("Missing pair IDs:", missing_pair_ids)

    print("\n--- Split distributions ---")
    for split in sorted(split_counts):
        counts = label_counts[split]
        print(
            f"{split:20} "
            f"negative={counts[0]:>10,} "
            f"positive={counts[1]:>10,} "
            f"total={split_counts[split]:>10,}"
        )

    print("\n--- Pair integrity ---")
    print("Duplicate pair IDs:", duplicate_pairs[0])
    print("Extra duplicate occurrences:", duplicate_pairs[1])
    print("Pair IDs appearing across splits:", conflicting_pairs)

    print("\n--- Feature integrity ---")
    print("Features with missing values:", int((missing_counts > 0).sum()))
    print("Features with non-finite values:", int((nonfinite_counts > 0).sum()))

    constant_features = [
        feature_columns[i]
        for i in range(feature_count)
        if minimums[i] == maximums[i]
    ]

    print("Constant features:", len(constant_features))
    if constant_features:
        print(constant_features[:30])

    direct_leakage = [
        feature_columns[i]
        for i in range(feature_count)
        if label_match[i] or inverse_label_match[i]
    ]

    print("Features exactly matching label or inverse:", direct_leakage)

    if name == "pan20":
        print("\n--- Author split integrity ---")
        for first, second in [
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ]:
            overlap = author_sets[first] & author_sets[second]
            print(f"{first} / {second} author overlap: {len(overlap)}")

    if name == "discord":
        record_overlap = connection.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT record_id
                FROM record_splits
                GROUP BY record_id
                HAVING COUNT(DISTINCT split) > 1
            )
        """).fetchone()[0]

        print("\n--- Record split integrity ---")
        print("Records appearing across splits:", record_overlap)

        print("\n--- Comparison type distribution ---")
        for (split, comparison), counts in sorted(comparison_counts.items()):
            print(
                f"{split:12} {comparison:25} "
                f"negative={counts[0]:>9,} "
                f"positive={counts[1]:>9,}"
            )

    connection.close()


def main():
    with tempfile.TemporaryDirectory(prefix="amipo_audit_") as temp_dir:
        audit_dataset("pan20", temp_dir)
        audit_dataset("discord", temp_dir)


if __name__ == "__main__":
    main()

