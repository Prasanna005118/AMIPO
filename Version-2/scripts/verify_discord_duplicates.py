
from collections import defaultdict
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


def main():
    config = get_dataset("discord")
    parquet = pq.ParquetFile(config.feature_file)

    feature_columns = [
        field.name
        for field in parquet.schema_arrow
        if field.name not in {
            "pair_id", "record_id", "split", "same_author",
            "comparison_type", "source_shard", "source_row",
        }
        and (
            pat.is_integer(field.type)
            or pat.is_floating(field.type)
        )
    ]

    with tempfile.TemporaryDirectory(prefix="amipo_duplicates_") as tmp:
        db = sqlite3.connect(Path(tmp) / "hashes.sqlite")
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")

        db.execute("""
            CREATE TABLE hashes (
                hash TEXT PRIMARY KEY,
                first_split TEXT,
                first_label INTEGER,
                occurrences INTEGER DEFAULT 1,
                split_conflict INTEGER DEFAULT 0,
                label_conflict INTEGER DEFAULT 0
            )
        """)

        print("Pass 1: Finding repeated feature-vector hashes...")

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=feature_columns + [
                "split", "same_author",
            ],
        ):
            frame = batch.to_pandas()

            hashes = pd.util.hash_pandas_object(
                frame[feature_columns],
                index=False,
            ).to_numpy(dtype=np.uint64)

            records = [
                (
                    f"{int(h):016x}",
                    str(split),
                    int(label),
                )
                for h, split, label in zip(
                    hashes,
                    frame["split"],
                    frame["same_author"],
                )
            ]

            db.executemany("""
                INSERT INTO hashes (
                    hash, first_split, first_label
                )
                VALUES (?, ?, ?)
                ON CONFLICT(hash) DO UPDATE SET
                    occurrences = occurrences + 1,
                    split_conflict = MAX(
                        split_conflict,
                        first_split != excluded.first_split
                    ),
                    label_conflict = MAX(
                        label_conflict,
                        first_label != excluded.first_label
                    )
            """, records)

        db.commit()

        candidates = {
            row[0]
            for row in db.execute("""
                SELECT hash FROM hashes
                WHERE occurrences > 1
            """)
        }

        print("Repeated hash groups:", len(candidates))

        if not candidates:
            print("No duplicate candidates found.")
            return

        print("\nPass 2: Verifying exact feature equality...")

        groups = defaultdict(list)

        columns = feature_columns + [
            "pair_id", "record_id", "split", "same_author",
            "comparison_type",
        ]

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns,
        ):
            frame = batch.to_pandas()

            hashes = pd.util.hash_pandas_object(
                frame[feature_columns],
                index=False,
            ).to_numpy(dtype=np.uint64)

            mask = np.array([
                f"{int(h):016x}" in candidates
                for h in hashes
            ])

            if not mask.any():
                continue

            selected = frame.loc[mask]

            for _, row in selected.iterrows():
                vector = row[feature_columns].to_numpy(
                    dtype=np.float64,
                    copy=True,
                )

                h = f"{int(hashes[row.name]):016x}"

                groups[h].append({
                    "vector": vector,
                    "pair_id": str(row["pair_id"]),
                    "record_id": str(row["record_id"]),
                    "split": str(row["split"]),
                    "label": int(row["same_author"]),
                    "comparison_type": str(row["comparison_type"]),
                })

        exact_groups = []
        hash_collisions = 0

        for h, rows in groups.items():
            partitions = []

            for row in rows:
                matched = False

                for partition in partitions:
                    if np.array_equal(
                        row["vector"],
                        partition[0]["vector"],
                    ):
                        partition.append(row)
                        matched = True
                        break

                if not matched:
                    partitions.append([row])

            if len(partitions) > 1:
                hash_collisions += 1

            for partition in partitions:
                if len(partition) > 1:
                    exact_groups.append(partition)

        cross_split = [
            group for group in exact_groups
            if len({row["split"] for row in group}) > 1
        ]

        conflicting_labels = [
            group for group in exact_groups
            if len({row["label"] for row in group}) > 1
        ]

        print("\n========== VERIFICATION RESULTS ==========")
        print("Hash candidate groups:", len(candidates))
        print("Exact duplicate vector groups:", len(exact_groups))
        print("Hash collisions detected:", hash_collisions)
        print("Exact duplicates across splits:", len(cross_split))
        print("Exact duplicates with conflicting labels:", len(conflicting_labels))

        for index, group in enumerate(cross_split, 1):
            print(f"\nCross-split duplicate group {index}")
            print("Occurrences:", len(group))

            for row in group[:5]:
                print({
                    key: value
                    for key, value in row.items()
                    if key != "vector"
                })

        db.close()


if __name__ == "__main__":
    main()

