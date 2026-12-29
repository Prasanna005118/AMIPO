
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from attackers.common import ROOT
from attackers.behavioural.temporal_fingerprints.dataset import (
    load_temporal_dataset,
)


SEED = 42

OUTPUT_DIR = (
    ROOT
    / "data/behavioural/temporal_fingerprints/processed"
)

PLATFORM_PAIRS = [
    ("instagram", "telegram"),
    ("instagram", "twitter"),
    ("telegram", "twitter"),
]


def build_identity_split(dataset=None):
    """
    Create identity-disjoint train/validation/test partitions.

    Stratification is performed using the number of profiles
    associated with each identity.

    All profiles belonging to one identity are assigned to
    exactly one partition.
    """

    if dataset is None:
        dataset = load_temporal_dataset()

    profile_metadata = pd.DataFrame([
        {
            "profile_id": profile.profile_id,
            "identity": profile.identity,
            "platform": profile.platform,
        }
        for profile in dataset.profiles
    ])

    identity_frame = (
        profile_metadata
        .groupby("identity")
        .agg(
            profile_count=("profile_id", "count"),
            platforms=(
                "platform",
                lambda values: tuple(sorted(set(values))),
            ),
        )
        .reset_index()
    )

    if identity_frame["identity"].duplicated().any():
        raise ValueError("Duplicate identities in identity table.")

    if len(identity_frame) != 123:
        raise ValueError(
            f"Expected 123 identities, found {len(identity_frame)}."
        )

    # First split: 70% train, 30% holdout.
    train_ids, holdout_ids = train_test_split(
        identity_frame,
        test_size=0.30,
        random_state=SEED,
        stratify=identity_frame["profile_count"],
    )

    # Second split: divide the 30% holdout equally.
    validation_ids, test_ids = train_test_split(
        holdout_ids,
        test_size=0.50,
        random_state=SEED,
        stratify=holdout_ids["profile_count"],
    )

    assignments = {}

    for split_name, split_frame in [
        ("train", train_ids),
        ("validation", validation_ids),
        ("test", test_ids),
    ]:
        for identity in split_frame["identity"]:
            assignments[identity] = split_name

    identity_frame["split"] = identity_frame["identity"].map(
        assignments
    )

    profile_metadata["split"] = profile_metadata["identity"].map(
        assignments
    )

    if profile_metadata["split"].isna().any():
        raise ValueError("Some profiles have no split assignment.")

    # Identity-disjointness verification.
    split_identity_sets = {
        name: set(
            profile_metadata.loc[
                profile_metadata["split"] == name,
                "identity",
            ]
        )
        for name in ["train", "validation", "test"]
    }

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = (
            split_identity_sets[first]
            & split_identity_sets[second]
        )

        if overlap:
            raise AssertionError(
                f"Identity leakage between {first} and {second}: "
                f"{len(overlap)} identities."
            )

    if len(assignments) != len(identity_frame):
        raise AssertionError("Some identities were not assigned.")

    if profile_metadata["profile_id"].nunique() != len(profile_metadata):
        raise AssertionError("Duplicate profile IDs.")

    # Calculate pair availability in each partition.
    pair_coverage = {}

    for split_name in ["train", "validation", "test"]:
        split_profiles = profile_metadata[
            profile_metadata["split"] == split_name
        ]

        identity_platforms = (
            split_profiles
            .groupby("identity")["platform"]
            .apply(set)
        )

        pair_coverage[split_name] = {}

        for platform_a, platform_b in PLATFORM_PAIRS:
            profiles_a = split_profiles[
                split_profiles["platform"] == platform_a
            ]

            profiles_b = split_profiles[
                split_profiles["platform"] == platform_b
            ]

            positive_count = sum(
                platform_a in platforms and platform_b in platforms
                for platforms in identity_platforms
            )

            candidate_count = len(profiles_a) * len(profiles_b)

            pair_coverage[split_name][
                f"{platform_a}__{platform_b}"
            ] = {
                "profiles_a": int(len(profiles_a)),
                "profiles_b": int(len(profiles_b)),
                "positive_pairs": int(positive_count),
                "negative_pairs": int(
                    candidate_count - positive_count
                ),
                "candidate_pairs": int(candidate_count),
            }

    # Persist split assignments.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    profile_metadata.to_parquet(
        OUTPUT_DIR / "identity_splits.parquet",
        index=False,
    )

    identity_frame.to_parquet(
        OUTPUT_DIR / "identity_split_summary.parquet",
        index=False,
    )

    manifest = {
        "dataset": dataset.summary,
        "seed": SEED,
        "split_strategy": (
            "identity_disjoint_70_15_15_stratified_by_profile_count"
        ),
        "identity_counts": {
            name: int(len(ids))
            for name, ids in split_identity_sets.items()
        },
        "profile_counts": {
            name: int(
                (profile_metadata["split"] == name).sum()
            )
            for name in ["train", "validation", "test"]
        },
        "identity_profile_count_distribution": {
            name: {
                str(k): int(v)
                for k, v in (
                    identity_frame[
                        identity_frame["split"] == name
                    ]["profile_count"]
                    .value_counts()
                    .sort_index()
                    .items()
                )
            }
            for name in ["train", "validation", "test"]
        },
        "platform_pair_coverage": pair_coverage,
        "identity_disjoint": True,
    }

    with (OUTPUT_DIR / "split_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    return profile_metadata, manifest


if __name__ == "__main__":
    profile_metadata, manifest = build_identity_split()

    print("\n========== IDENTITY SPLIT ==========")

    print("\nIdentity counts:")
    for split, count in manifest["identity_counts"].items():
        print(f"{split}: {count}")

    print("\nProfile counts:")
    for split, count in manifest["profile_counts"].items():
        print(f"{split}: {count}")

    print("\nProfiles per identity distribution:")
    for split, distribution in (
        manifest["identity_profile_count_distribution"].items()
    ):
        print(split, distribution)

    print("\n========== PLATFORM PAIR COVERAGE ==========")

    for split, pairs in manifest["platform_pair_coverage"].items():
        print(f"\n{split.upper()}")

        for pair, metrics in pairs.items():
            print(
                f"{pair}: "
                f"positive={metrics['positive_pairs']}, "
                f"negative={metrics['negative_pairs']}, "
                f"candidates={metrics['candidate_pairs']}"
            )

    print("\n========== LEAKAGE CHECK ==========")
    print("Identity disjoint:", manifest["identity_disjoint"])

    print("\nSaved:")
    print(OUTPUT_DIR / "identity_splits.parquet")
    print(OUTPUT_DIR / "identity_split_summary.parquet")
    print(OUTPUT_DIR / "split_manifest.json")
