
from collections import defaultdict, Counter
from pathlib import Path
import sys
import tempfile
import sqlite3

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

    metadata = {
        "pair_id", "record_id", "split", "same_author",
        "comparison_type", "source_shard", "source_row",
    }

    features = [
        f.name for f in parquet.schema_arrow
        if f.name not in metadata
        and (pat.is_integer(f.type) or pat.is_floating(f.type))
    ]

    with tempfile.TemporaryDirectory() as tmp:
        db = sqlite3.connect(Path(tmp) / "hashes.sqlite")

        db.execute("""
            CREATE TABLE hashes (
                hash TEXT PRIMARY KEY,
                occurrences INTEGER DEFAULT 1
            )
        """)

        # Pass 1: identify repeated vectors.
        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=features,
        ):
            frame = batch.to_pandas()

            hashes = pd.util.hash_pandas_object(
                frame[features],
                index=False,
            ).to_numpy(dtype=np.uint64)

            db.executemany("""
                INSERT INTO hashes VALUES (?, 1)
                ON CONFLICT(hash) DO UPDATE SET
                    occurrences = occurrences + 1
            """, [
                (f"{int(h):016x}",)
                for h in hashes
            ])

        db.commit()

        candidates = {
            row[0]: row[1]
            for row in db.execute("""
                SELECT hash, occurrences
                FROM hashes
                WHERE occurrences > 1
            """)
        }

        print("Duplicate groups:", len(candidates))

        # Pass 2: inspect only duplicate candidates.
        groups = defaultdict(list)

        columns = features + [
            "pair_id", "record_id", "split",
            "same_author", "comparison_type",
            "source_shard", "source_row",
        ]

        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=columns,
        ):
            frame = batch.to_pandas()

            hashes = pd.util.hash_pandas_object(
                frame[features],
                index=False,
            ).to_numpy(dtype=np.uint64)

            for i, h in enumerate(hashes):
                key = f"{int(h):016x}"

                if key not in candidates:
                    continue

                row = frame.iloc[i]

                vector = row[features].to_numpy(
                    dtype=np.float64,
                    copy=True,
                )

                groups[key].append({
                    "vector": vector,
                    "pair_id": row["pair_id"],
                    "record_id": row["record_id"],
                    "split": row["split"],
                    "label": int(row["same_author"]),
                    "comparison_type": row["comparison_type"],
                    "source_shard": row["source_shard"],
                })

        print("\n========== DUPLICATE VECTOR ANALYSIS ==========")

        for number, (key, rows) in enumerate(
            sorted(groups.items(), key=lambda x: -len(x[1])),
            1,
        ):
            vector = rows[0]["vector"]

            nonzero = np.flatnonzero(vector)
            split_counts = Counter(r["split"] for r in rows)
            shard_counts = Counter(str(r["source_shard"]) for r in rows)

            print(f"\nGroup {number}: {len(rows)} occurrences")
            print("Splits:", dict(split_counts))
            print("Labels:", dict(Counter(r["label"] for r in rows)))
            print("Comparison types:", dict(Counter(
                r["comparison_type"] for r in rows
            )))
            print("Source shards:", dict(shard_counts))
            print("Nonzero features:", len(nonzero), "/", len(features))
            print("Unique feature values:", len(np.unique(vector)))

            print("Sample records:")
            for row in rows[:4]:
                print(
                    row["record_id"],
                    row["split"],
                    row["label"],
                    row["source_shard"],
                )

            print("First nonzero features:")
            for i in nonzero[:12]:
                print(f"  {features[i]} = {vector[i]}")

        db.close()


if __name__ == "__main__":
    main()

