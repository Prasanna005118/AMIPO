
#!/usr/bin/env python3
"""
Stochastic trajectory time-shifting protector for AMIPO Version-2.

Each (user, platform) trajectory receives one independently sampled temporal
offset. The same offset is applied to every timestamp in that trajectory.

Preserves:
- Within-trajectory event ordering
- Exact inter-event time gaps
- Latitude, longitude, and log_distance
- Identity, platform, split, and record metadata

Rebuilds:
- hour_sin, hour_cos
- weekday_sin, weekday_cos
- log_gap

This is NOT a formal differential-privacy mechanism.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = ROOT / "data/sequences/xsitetraj_gru.parquet"

DEFAULT_OUTPUT = (
    ROOT / "results/protectors/research/temporal/"
    "xsitetraj_gru_stochastic_shift_protected.parquet"
)

DEFAULT_FEATURE_OUTPUT = (
    ROOT / "results/protectors/research/temporal/"
    "xsitetraj_gru_stochastic_shift_features_protected.parquet"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply one random time offset per user-platform trajectory."
    )

    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--features-output",
        type=Path,
        default=DEFAULT_FEATURE_OUTPUT,
    )
    parser.add_argument(
        "--max-shift-hours",
        type=float,
        default=168.0,
        help="Sample offsets uniformly from [-H, +H]. Default: 168 hours.",
    )
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def as_timestamp_list(values, row_number):
    """Parse timestamps while preserving timezone information."""

    parsed = pd.to_datetime(list(values), errors="coerce")

    if parsed.isna().any():
        raise ValueError(
            f"Invalid/NaT timestamp in sequence row {row_number}."
        )

    return list(parsed)


def timestamp_index(values):
    """
    Create a DatetimeIndex and normalize its resolution to nanoseconds.

    Important:
    Parquet timestamps may use milliseconds or microseconds.
    DatetimeIndex.asi8 returns integers in the index's native resolution,
    so comparing raw asi8 values across different resolutions is incorrect.
    """

    return pd.DatetimeIndex(values).as_unit("ns")


def validate_shift(original, shifted, row_number):
    """Verify ordering and exact inter-event gap preservation."""

    original_index = timestamp_index(original)
    shifted_index = timestamp_index(shifted)

    if len(original_index) != len(shifted_index):
        raise RuntimeError(
            f"Sequence length changed in row {row_number}."
        )

    if not shifted_index.is_monotonic_increasing:
        raise RuntimeError(
            f"Time shifting changed event order in row {row_number}."
        )

    if len(original_index) <= 1:
        return

    # Both arrays are now expressed in nanoseconds.
    original_ns = [int(x) for x in original_index.asi8]
    shifted_ns = [int(x) for x in shifted_index.asi8]

    # Python integer arithmetic avoids int64 subtraction overflow.
    original_gaps = [
        b - a for a, b in zip(original_ns, original_ns[1:])
    ]

    shifted_gaps = [
        b - a for a, b in zip(shifted_ns, shifted_ns[1:])
    ]

    if original_gaps != shifted_gaps:
        for gap_number, (before, after) in enumerate(
            zip(original_gaps, shifted_gaps)
        ):
            if before != after:
                raise RuntimeError(
                    f"Gap mismatch in row {row_number}, "
                    f"gap {gap_number}: "
                    f"original={before} ns, shifted={after} ns."
                )

        raise RuntimeError(
            f"Inter-event gap mismatch in row {row_number}."
        )


def rebuild_temporal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Rebuild feature indices 2..6 from shifted timestamps.

    Feature layout:
        0 latitude
        1 longitude
        2 hour_sin
        3 hour_cos
        4 weekday_sin
        5 weekday_cos
        6 log_gap
        7 log_distance
    """

    rebuilt = frame.copy()
    rebuilt_sequences = []

    for row_number, row in enumerate(
        rebuilt.itertuples(index=False)
    ):

        timestamps = timestamp_index(
            as_timestamp_list(row.timestamps, row_number)
        )

        vectors = [
            np.asarray(step, dtype=np.float32).copy()
            for step in row.features
        ]

        if len(timestamps) != len(vectors):
            raise ValueError(
                f"Row {row_number}: {len(timestamps)} timestamps "
                f"but {len(vectors)} feature vectors."
            )

        if any(vector.shape != (8,) for vector in vectors):
            raise ValueError(
                f"Row {row_number}: expected 8 features per event."
            )

        hours = timestamps.hour.to_numpy(dtype=np.float64)
        weekdays = timestamps.day_of_week.to_numpy(dtype=np.float64)

        hour_angle = 2.0 * np.pi * hours / 24.0
        weekday_angle = 2.0 * np.pi * weekdays / 7.0

        gap_seconds = (
            timestamps.to_series()
            .diff()
            .dt.total_seconds()
            .fillna(0.0)
            .clip(lower=0.0)
            .to_numpy(dtype=np.float64)
        )

        for i, vector in enumerate(vectors):
            vector[2] = np.sin(hour_angle[i])
            vector[3] = np.cos(hour_angle[i])
            vector[4] = np.sin(weekday_angle[i])
            vector[5] = np.cos(weekday_angle[i])
            vector[6] = np.log1p(gap_seconds[i])

        rebuilt_sequences.append(
            [vector.tolist() for vector in vectors]
        )

    rebuilt["features"] = rebuilt_sequences

    return rebuilt


def verify_metadata(original, protected):
    """Verify columns that must remain unchanged."""

    columns = [
        "unified_user_id",
        "platform",
        "split",
        "sequence_length",
        "record_ids",
        "timestamp_flags",
    ]

    for column in columns:
        if not original[column].equals(protected[column]):
            raise RuntimeError(
                f"Unexpected change to metadata column: {column}"
            )


def verify_spatial_features(original, protected):
    """Verify latitude, longitude, and log_distance remain unchanged."""

    for row_number, (original_sequence, protected_sequence) in enumerate(
        zip(original["features"], protected["features"])
    ):

        if len(original_sequence) != len(protected_sequence):
            raise RuntimeError(
                f"Feature sequence length changed in row {row_number}."
            )

        for event_number, (old_step, new_step) in enumerate(
            zip(original_sequence, protected_sequence)
        ):

            old = np.asarray(old_step, dtype=np.float32)
            new = np.asarray(new_step, dtype=np.float32)

            if not np.array_equal(old[[0, 1, 7]], new[[0, 1, 7]]):
                raise RuntimeError(
                    f"Spatial feature changed in row {row_number}, "
                    f"event {event_number}."
                )


def main():
    args = parse_args()

    if args.max_shift_hours <= 0:
        raise ValueError(
            "--max-shift-hours must be positive."
        )

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    print(f"Loading: {args.input}")

    frame = pd.read_parquet(args.input)

    required = {
        "unified_user_id",
        "platform",
        "split",
        "sequence_length",
        "record_ids",
        "timestamps",
        "timestamp_flags",
        "features",
    }

    missing = required.difference(frame.columns)

    if missing:
        raise ValueError(
            f"Input is missing required columns: {sorted(missing)}"
        )

    print(f"Loaded {len(frame):,} trajectories.")

    rng = np.random.default_rng(args.seed)

    protected = frame.copy()
    sampled_offsets = []

    print("Applying stochastic trajectory time shifts...")

    for row_number, row in enumerate(
        frame.itertuples(index=False)
    ):

        original = as_timestamp_list(
            row.timestamps,
            row_number,
        )

        # One independent offset per user-platform trajectory.
        offset_hours = float(
            rng.uniform(
                -args.max_shift_hours,
                args.max_shift_hours,
            )
        )

        offset = pd.to_timedelta(
            offset_hours,
            unit="h",
        )

        shifted = [
            timestamp + offset
            for timestamp in original
        ]

        # Validate ordering and exact gaps after normalizing
        # timestamp resolution to nanoseconds.
        validate_shift(
            original,
            shifted,
            row_number,
        )

        protected.at[
            protected.index[row_number],
            "timestamps",
        ] = shifted

        sampled_offsets.append(offset_hours)

        if (row_number + 1) % 5000 == 0:
            print(
                f"  Processed {row_number + 1:,}/"
                f"{len(frame):,} trajectories."
            )

    print("Timestamp shifting complete.")

    print("Rebuilding temporal features...")

    feature_protected = rebuild_temporal_features(
        protected
    )

    print("Verifying metadata invariants...")

    verify_metadata(
        frame,
        protected,
    )

    print("Verifying spatial feature invariants...")

    verify_spatial_features(
        frame,
        feature_protected,
    )

    print("All invariants passed.")

    # Save outputs.
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.features_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    protected.to_parquet(
        args.output,
        index=False,
    )

    feature_protected.to_parquet(
        args.features_output,
        index=False,
    )

    report = {
        "input": str(args.input),
        "protected_timestamps": str(args.output),
        "protected_features": str(args.features_output),
        "rows": int(len(frame)),
        "seed": int(args.seed),
        "mechanism": (
            "One independent uniform time offset per "
            "user-platform trajectory."
        ),
        "offset_distribution": {
            "type": "uniform",
            "minimum_hours": -float(args.max_shift_hours),
            "maximum_hours": float(args.max_shift_hours),
        },
        "sampled_offset_summary_hours": {
            "min": float(np.min(sampled_offsets)),
            "max": float(np.max(sampled_offsets)),
            "mean": float(np.mean(sampled_offsets)),
            "std": float(np.std(sampled_offsets)),
        },
        "invariants": {
            "sequence_order_preserved": True,
            "inter_event_gaps_preserved": True,
            "identity_platform_split_and_record_ids_preserved": True,
            "latitude_longitude_log_distance_preserved": True,
            "hour_weekday_and_log_gap_features_rebuilt": True,
        },
        "formal_privacy_guarantee": None,
        "note": (
            "This is a stochastic temporal transformation, "
            "not a formal differential-privacy guarantee. "
            "Per-trajectory offsets are not written to the output dataset."
        ),
    }

    report_path = args.features_output.with_suffix(
        ".report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2)
    )

    print()
    print("=" * 60)
    print("STOCHASTIC TRAJECTORY TIME SHIFTING COMPLETE")
    print("=" * 60)
    print(f"Trajectories: {len(frame):,}")
    print(f"Offset range: ±{args.max_shift_hours:g} hours")
    print(f"Seed: {args.seed}")
    print()
    print("Preserved:")
    print("  - Event ordering")
    print("  - Exact inter-event gaps")
    print("  - Spatial features")
    print("  - Identity and sequence metadata")
    print()
    print("Rebuilt:")
    print("  - hour_sin / hour_cos")
    print("  - weekday_sin / weekday_cos")
    print("  - log_gap")
    print()
    print(f"Protected timestamps: {args.output}")
    print(f"Protected features:   {args.features_output}")
    print(f"Report:               {report_path}")


if __name__ == "__main__":
    main()

