
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from temporal_common import (
    parse_ts,
    rebuild_features as rebuild_temporal_features,
)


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
        raise ValueError(
            "Original and protected row counts differ."
        )

    for col in IDENTITY_COLUMNS:
        if not original[col].equals(protected[col]):
            raise ValueError(
                f"Sequence alignment mismatch: {col}"
            )

    for i, (a, b) in enumerate(
        zip(
            original["timestamps"],
            protected["timestamps"],
        )
    ):
        if len(a) != len(b):
            raise ValueError(
                f"Timestamp length mismatch at row {i}"
            )

        if len(a) != int(
            original.iloc[i]["sequence_length"]
        ):
            raise ValueError(
                f"Original sequence length mismatch at row {i}"
            )


def rebuild_features(
    original_features,
    protected_timestamps,
):
    timestamps = parse_ts(protected_timestamps)

    rebuilt = rebuild_temporal_features(
        original_features,
        timestamps,
    )

    return [
        row.astype(np.float32)
        for row in rebuilt
    ]


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild temporal feature vectors from protected "
            "timestamps. Existing output is preserved unless "
            "--force is supplied."
        )
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=SOURCE,
        help="Original sequence parquet.",
    )

    parser.add_argument(
        "--protected",
        type=Path,
        default=PROTECTED,
        help="Protected timestamp parquet.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
        help="Destination parquet.",
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Validate and calculate feature changes "
            "without writing output."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Back up an existing output before replacing it."
        ),
    )

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    source = args.source.expanduser().resolve()
    protected_path = (
        args.protected.expanduser().resolve()
    )
    output_path = args.output.expanduser().resolve()

    # Validate inputs before doing any processing.
    if not source.is_file():
        raise FileNotFoundError(
            f"Original sequence dataset not found: {source}"
        )

    if not protected_path.is_file():
        raise FileNotFoundError(
            f"Protected timestamp dataset not found: "
            f"{protected_path}"
        )

    # Never overwrite existing evidence implicitly.
    if (
        output_path.exists()
        and not args.force
        and not args.check
    ):
        raise FileExistsError(
            f"Refusing to overwrite existing output: "
            f"{output_path}\n"
            "Use --check to validate without writing, "
            "or --force to back it up and replace it."
        )

    print("Loading datasets...")

    original = pd.read_parquet(source)
    protected = pd.read_parquet(protected_path)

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
            raise ValueError(
                f"{name} dataset missing columns: "
                f"{sorted(missing)}"
            )

    print("Validating sequence alignment...")

    validate_alignment(original, protected)

    output = protected.copy(deep=True)

    max_difference = 0.0
    changed_sequences = 0

    print("Rebuilding protected features...")

    for i in range(len(output)):
        original_features = (
            original.iloc[i]["features"]
        )

        protected_timestamps = (
            protected.iloc[i]["timestamps"]
        )

        rebuilt = rebuild_features(
            original_features,
            protected_timestamps,
        )

        before = np.stack([
            np.asarray(step, dtype=np.float32)
            for step in original_features
        ])

        after = np.stack(rebuilt)

        if before.shape != after.shape:
            raise ValueError(
                f"Feature shape mismatch at row {i}: "
                f"{before.shape} != {after.shape}"
            )

        difference = (
            float(np.max(np.abs(before - after)))
            if before.size
            else 0.0
        )

        max_difference = max(
            max_difference,
            difference,
        )

        if difference > 1e-7:
            changed_sequences += 1

        output.at[i, "features"] = rebuilt

    print()
    print("TEMPORAL PROTECTED FEATURE DATASET")
    print("----------------------------------")
    print(f"Original sequences:       {len(original)}")
    print(f"Protected sequences:      {len(protected)}")
    print(f"Sequences with changes:   {changed_sequences}")
    print(
        f"Maximum feature change:   "
        f"{max_difference:.8f}"
    )

    # Validation-only mode: absolutely no output writes.
    if args.check:
        print()
        print("CHECK COMPLETE: no output was written.")
        print(f"Would write: {output_path}")
        return 0

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Back up an existing output before replacement.
    if output_path.exists():
        if not args.force:
            raise FileExistsError(
                f"Refusing to overwrite existing output: "
                f"{output_path}"
            )

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        backup = output_path.with_name(
            output_path.name + f".bak_{stamp}"
        )

        shutil.copy2(output_path, backup)

        print(f"Existing output backed up to: {backup}")

    # Write to a temporary file first.
    temporary_output = output_path.with_name(
        output_path.name + ".tmp.parquet"
    )

    try:
        output.to_parquet(
            temporary_output,
            index=False,
        )

        print("Verifying written parquet...")

        check = pd.read_parquet(
            temporary_output
        )

        if len(check) != len(original):
            raise RuntimeError(
                "Output row count verification failed."
            )

        for col in IDENTITY_COLUMNS:
            if not original[col].equals(check[col]):
                raise RuntimeError(
                    f"Output alignment verification failed: "
                    f"{col}"
                )

        # Atomic replacement on the same filesystem.
        temporary_output.replace(output_path)

    finally:
        if temporary_output.exists():
            temporary_output.unlink()

    print()
    print("TEMPORAL FEATURE REBUILD COMPLETE")
    print("---------------------------------")
    print(f"Output: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
