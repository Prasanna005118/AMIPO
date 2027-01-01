
from pathlib import Path
import json

import pandas as pd
import pyarrow.parquet as pq
from data.dataset_registry import DATA_ROOT


ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = (
    DATA_ROOT / "source/RealWorldData/authorship-attribution-data/0.parquet"
)

OUTPUT_FILE = (
    ROOT
    / "results/audits/discord_mixed_record_inspection.json"
)

FIELDS = [
    "base_messages",
    "same_author_messages",
    "different_author_messages",
]


def classify(value):
    if pd.isna(value):
        return "missing"

    text = str(value).strip()

    if not text:
        return "empty"

    parts = text.split()

    numeric_tokens = sum(
        token.replace(".", "", 1).replace("-", "", 1).isdigit()
        for token in parts
    )

    if numeric_tokens == len(parts):
        return "numeric"

    if numeric_tokens > 0:
        return "mixed"

    return "text"


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {SOURCE_FILE}"
        )

    table = pq.read_table(
        SOURCE_FILE,
        columns=FIELDS,
    )

    frame = table.to_pandas()

    print("Rows inspected:", f"{len(frame):,}")

    summaries = {}
    mixed_indices = set()

    for field in FIELDS:
        categories = frame[field].map(classify)

        summaries[field] = {
            str(key): int(value)
            for key, value in categories.value_counts().items()
        }

        mixed_indices.update(
            frame.index[
                categories.isin(["numeric", "mixed"])
            ].tolist()
        )

    print("\n--- Field classifications ---")

    for field, counts in summaries.items():
        print(f"\n{field}")

        for category, count in counts.items():
            print(f"  {category:10}: {count:,}")

    print("\nRows with at least one numeric or mixed field:",
          f"{len(mixed_indices):,}")

    examples = []

    # Show representative examples, prioritizing mixed and numeric content.
    for index in sorted(mixed_indices):
        row = frame.loc[index]

        categories = {
            field: classify(row[field])
            for field in FIELDS
        }

        examples.append({
            "row_index": int(index),
            "categories": categories,
            "messages": {
                field: str(row[field])[:1500]
                for field in FIELDS
            },
        })

        if len(examples) >= 30:
            break

    print("\n--- Representative records ---")

    for example in examples:
        print(f"\nRow {example['row_index']}")
        print("Categories:", example["categories"])

        for field, value in example["messages"].items():
            print(f"\n{field}:")
            print(value)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "source": str(SOURCE_FILE),
        "rows_inspected": len(frame),
        "field_classifications": summaries,
        "rows_with_numeric_or_mixed_fields": len(mixed_indices),
        "examples": examples,
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nInspection report:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
