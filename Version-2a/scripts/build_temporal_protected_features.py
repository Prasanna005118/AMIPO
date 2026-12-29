from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/sequences/xsitetraj_gru.parquet"
PROTECTED = (
    ROOT
    / "results/protectors/research/temporal/"
    / "xsitetraj_gru_temporal_protected.parquet"
)
OUTPUT = (
    ROOT
    / "results/protectors/research/temporal/"
    / "xsitetraj_gru_temporal_features_protected.parquet"
)

IDENTITY_COLUMNS = [
    "unified_user_id",
    "platform",
    "split",
    "sequence_length",
]

def validate_alignment(original, protected):
    if len(original) != len(protected):
        raise ValueError("Original and protected row counts differ.")

    for col in IDENTITY_COLUMNS:
        if not original[col].equals(protected[col]):
            raise ValueError(f"Sequence alignment mismatch: {col}")

    for i, (a, b) in enumerate(
        zip(original["timestamps"], protected["timestamps"])
    ):
        if len(a) != len(b):
            raise ValueError(f"Timestamp length mismatch at row {i}")

        if len(a) != int(original.iloc[i]["sequence_length"]):
            raise ValueError(f"Original sequence length mismatch at row {i}")


def rebuild_features(original_features, protected_timestamps):
    original_features = np.stack([
        np.asarray(step, dtype=np.float32)
        for step in original_features
    ])

    timestamps = pd.to_datetime(
        list(protected_timestamps),
        utc=True,
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError("Protected sequence contains invalid timestamps.")

    if len(timestamps) != len(original_features):
        raise ValueError("Feature/timestamp sequence length mismatch.")

    # Preserve event order. Do not independently sort timestamps.
    hours = timestamps.hour.to_numpy(dtype=np.float64)
    weekdays = timestamps.dayofweek.to_numpy(dtype=np.float64)

    hour_sin = np.sin(2.0 * np.pi * hours / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hours / 24.0)

    weekday_sin = np.sin(2.0 * np.pi * weekdays / 7.0)
    weekday_cos = np.cos(2.0 * np.pi * weekdays / 7.0)

    seconds = timestamps.asi8.astype(np.float64) / 1e9
    gaps = np.diff(seconds, prepend=seconds[0])
    gaps = np.maximum(gaps, 0.0)
    log_gap = np.log1p(gaps)

    rebuilt = original_features.copy()

    rebuilt[:, 2] = hour_sin
    rebuilt[:, 3] = hour_cos
    rebuilt[:, 4] = weekday_sin
    rebuilt[:, 5] = weekday_cos
    rebuilt[:, 6] = log_gap

    # Dimensions 0, 1 and 7 remain unchanged:
    # latitude, longitude and log_distance.

    return [row.astype(np.float32) for row in rebuilt]


def main():
    original = pd.read_parquet(SOURCE)
    protected = pd.read_parquet(PROTECTED)

    required = {
        "unified_user_id",
        "platform",
        "split",
        "sequence_length",
        "timestamps",
        "features",
    }

    for name, frame in [
        ("original", original),
        ("protected", protected),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} dataset missing columns: {missing}")

    validate_alignment(original, protected)

    output = protected.copy(deep=True)

    max_difference = 0.0
    changed_sequences = 0

    for i in range(len(output)):
        original_features = original.iloc[i]["features"]
        protected_timestamps = protected.iloc[i]["timestamps"]

        rebuilt = rebuild_features(
            original_features,
            protected_timestamps,
        )

        before = np.stack([
            np.asarray(step, dtype=np.float32)
            for step in original_features
        ])
        after = np.stack(rebuilt)

        difference = float(np.max(np.abs(before - after)))
        max_difference = max(max_difference, difference)

        if difference > 1e-7:
            changed_sequences += 1

        output.at[i, "features"] = rebuilt

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(OUTPUT, index=False)

    # Reload and verify the written artifact.
    check = pd.read_parquet(OUTPUT)

    if len(check) != len(original):
        raise RuntimeError("Output row count verification failed.")

    for col in IDENTITY_COLUMNS:
        if not original[col].equals(check[col]):
            raise RuntimeError(f"Output alignment verification failed: {col}")

    print("\nTEMPORAL PROTECTED FEATURE DATASET")
    print("----------------------------------")
    print(f"Original sequences:       {len(original)}")
    print(f"Protected sequences:      {len(check)}")
    print(f"Sequences with changes:   {changed_sequences}")
    print(f"Maximum feature change:   {max_difference:.8f}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
