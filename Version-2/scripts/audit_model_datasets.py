from collections import defaultdict
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_registry import DATA_ROOT

def audit_csv():
    path = DATA_ROOT / "metadata/metadata_v2.csv"
    df = pd.read_csv(path)

    print("\n=== METADATA V2 ===")
    print("Rows:", len(df))
    print("Features:", len(df.columns) - 3)
    print("Missing values:", int(df.isna().sum().sum()))

    print("\nSplit distribution:")
    print(pd.crosstab(df["split"], df["label"]))

    print("\nLabel distribution:")
    print(df["label"].value_counts())


def audit_discord():
    path = DATA_ROOT / "stylometric/discord.parquet"
    parquet = pq.ParquetFile(path)

    counts = defaultdict(lambda: [0, 0, 0])

    for batch in parquet.iter_batches(
        columns=["split", "same_author"],
        batch_size=100_000,
    ):
        df = batch.to_pandas()

        grouped = df.groupby(
            ["split", "same_author"],
            observed=True,
        ).size()

        for (split, label), count in grouped.items():
            counts[split][int(label)] += int(count)

    print("\n=== DISCORD ===")
    print("Rows:", parquet.metadata.num_rows)
    print("Columns:", len(parquet.schema_arrow.names))

    for split, values in sorted(counts.items()):
        print(
            f"{split:12} "
            f"negative={values[0]:>10,} "
            f"positive={values[1]:>10,} "
            f"total={sum(values):>10,}"
        )


if __name__ == "__main__":
    audit_csv()
    audit_discord()

