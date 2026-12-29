
from pathlib import Path

import numpy as np
import pandas as pd

from attackers.common import ROOT
from attackers.behavioural.temporal_fingerprints.dataset import (
    load_temporal_dataset,
)
from attackers.behavioural.temporal_fingerprints.features import (
    build_feature_matrix,
)
from attackers.behavioural.temporal_fingerprints.ks_attacker import (
    calculate_ks,
)


PROCESSED_DIR = (
    ROOT
    / "data/behavioural/temporal_fingerprints/processed"
)

OUTPUT_DIR = PROCESSED_DIR / "pairs"

SPLIT_PATH = PROCESSED_DIR / "identity_splits.parquet"

PLATFORM_PAIRS = [
    ("instagram", "telegram"),
    ("instagram", "twitter"),
    ("telegram", "twitter"),
]


def build_pair_dataset(dataset=None):
    """
    Construct all cross-platform candidate pairs within each
    identity-disjoint partition.

    Identity labels are used only to construct supervised labels.
    They are never included in the model feature columns.
    """

    if dataset is None:
        dataset = load_temporal_dataset()

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Identity split missing: {SPLIT_PATH}"
        )

    X, metadata = build_feature_matrix(dataset)

    splits = pd.read_parquet(SPLIT_PATH)

    metadata = metadata.merge(
        splits[["profile_id", "split"]],
        on="profile_id",
        how="left",
        validate="one_to_one",
    )

    if metadata["split"].isna().any():
        raise ValueError("Some profiles have no split assignment.")

    if metadata["profile_id"].duplicated().any():
        raise ValueError("Duplicate profile IDs in feature metadata.")

    if len(metadata) != len(dataset.profiles):
        raise ValueError("Feature metadata/profile count mismatch.")

    feature_count = X.shape[1]

    if feature_count != 35:
        raise ValueError(
            f"Expected 35 profile features, found {feature_count}."
        )

    profile_features = {
        int(profile_id): X[index].astype(np.float32)
        for index, profile_id in enumerate(metadata["profile_id"])
    }

    profile_objects = {
        int(profile.profile_id): profile
        for profile in dataset.profiles
    }

    profile_metadata = metadata.set_index("profile_id")

    rows = []

    for split_name in ["train", "validation", "test"]:

        split_metadata = metadata[
            metadata["split"] == split_name
        ]

        for platform_a, platform_b in PLATFORM_PAIRS:

            profiles_a = split_metadata[
                split_metadata["platform"] == platform_a
            ]

            profiles_b = split_metadata[
                split_metadata["platform"] == platform_b
            ]

            for row_a in profiles_a.itertuples(index=False):

                profile_a_id = int(row_a.profile_id)
                feature_a = profile_features[profile_a_id]

                for row_b in profiles_b.itertuples(index=False):

                    profile_b_id = int(row_b.profile_id)
                    feature_b = profile_features[profile_b_id]

                    if row_a.identity == row_b.identity:
                        label = 1
                    else:
                        label = 0

                    absolute_difference = np.abs(
                        feature_a - feature_b
                    )

                    elementwise_product = (
                        feature_a * feature_b
                    )

                    ks_statistic = calculate_ks(
                        profile_objects[profile_a_id],
                        profile_objects[profile_b_id],
                    )

                    record = {
                        "profile_a": profile_a_id,
                        "profile_b": profile_b_id,
                        "platform_pair": (
                            f"{platform_a}__{platform_b}"
                        ),
                        "split": split_name,
                        "label": label,
                        "ks_statistic": ks_statistic,
                    }

                    for i in range(feature_count):
                        record[f"a_f{i:02d}"] = float(feature_a[i])
                        record[f"b_f{i:02d}"] = float(feature_b[i])
                        record[f"abs_f{i:02d}"] = float(
                            absolute_difference[i]
                        )
                        record[f"prod_f{i:02d}"] = float(
                            elementwise_product[i]
                        )

                    rows.append(record)

    pair_frame = pd.DataFrame(rows)

    if pair_frame.empty:
        raise ValueError("No candidate pairs were generated.")

    feature_columns = [
        column
        for column in pair_frame.columns
        if column.startswith(
            ("a_f", "b_f", "abs_f", "prod_f")
        )
    ]

    expected_feature_count = feature_count * 4

    if len(feature_columns) != expected_feature_count:
        raise AssertionError(
            f"Expected {expected_feature_count} feature columns, "
            f"found {len(feature_columns)}."
        )

    if not np.isfinite(
        pair_frame[feature_columns].to_numpy()
    ).all():
        raise ValueError("Non-finite pair features detected.")

    if pair_frame[
        ["profile_a", "profile_b", "platform_pair", "split"]
    ].duplicated().any():
        raise ValueError("Duplicate candidate pairs detected.")

    # Confirm every pair belongs to one identity-disjoint partition.
    profile_split = metadata.set_index("profile_id")["split"]

    for row in pair_frame.itertuples(index=False):
        if profile_split.loc[row.profile_a] != row.split:
            raise AssertionError("Profile A split mismatch.")

        if profile_split.loc[row.profile_b] != row.split:
            raise AssertionError("Profile B split mismatch.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "temporal_pair_features.parquet"

    pair_frame.to_parquet(
        output_path,
        index=False,
    )

    print("\n========== PAIR DATASET ==========")
    print("Total candidate pairs:", len(pair_frame))
    print("Profile feature dimensions:", feature_count)
    print("Pair feature dimensions:", len(feature_columns))
    print("Additional KS feature: 1")

    print("\n========== SPLIT DISTRIBUTION ==========")

    for split_name in ["train", "validation", "test"]:

        subset = pair_frame[
            pair_frame["split"] == split_name
        ]

        print(f"\n{split_name.upper()}")
        print("Candidates:", len(subset))
        print("Positive:", int(subset["label"].sum()))
        print("Negative:", int((subset["label"] == 0).sum()))

        for pair_name, group in subset.groupby("platform_pair"):

            print(
                f"{pair_name}: "
                f"candidates={len(group)}, "
                f"positive={int(group['label'].sum())}, "
                f"negative={int((group['label'] == 0).sum())}"
            )

    print("\nSaved:", output_path)

    return pair_frame


if __name__ == "__main__":
    build_pair_dataset()
