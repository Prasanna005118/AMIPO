
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from protectors.research.fasp_v2 import (
    FASPConfig,
    FeatureAwareStylometricProtector,
)


# ---------------------------------------------------------------------
# Paths and experiment configuration
# ---------------------------------------------------------------------

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "cross_platform"
    / "linksocial"
    / "profiles.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "protectors"
    / "research"
    / "fasp_combinations"
)

SEED = 42

# These are the six independently selectable protection modules.
FEATURES = [
    "username",
    "full_name",
    "bio",
    "external_url",
    "location",
    "picture_url",
]

# Fields that are derived from username/full_name and must not retain
# their original values after either source field has been changed.
DERIVED_FIELDS = ["bigrams"]


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def stable_hash(value: str, length: int = 10) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def platform_scoped_alias(
    value,
    platform,
    field: str,
    seed: int = SEED,
) -> str | None:
    """
    Deterministic pseudonymization.

    The platform is included in the hash so the same original username
    or full name does not receive the same alias across platforms.
    """
    if is_missing(value):
        return value

    original = str(value).strip()
    if not original:
        return value

    platform_value = "" if is_missing(platform) else str(platform).lower()

    raw = (
        f"{seed}|{field}|{platform_value}|{original.casefold()}"
    )

    digest = stable_hash(raw, 10)

    if field == "username":
        return f"user_{digest}"

    if field == "full_name":
        return f"Member {digest[:8]}"

    raise ValueError(f"Unsupported pseudonymization field: {field}")


def make_character_bigrams(username, full_name) -> list[str]:
    """
    Rebuild character bigrams from the currently protected username
    and full name.

    This prevents the old bigrams column from exposing original values.
    """
    parts = []

    for value in (username, full_name):
        if is_missing(value):
            continue

        normalized = re.sub(
            r"[^a-z0-9]+",
            "",
            str(value).lower(),
        )

        if normalized:
            parts.append(normalized)

    combined = "".join(parts)

    if len(combined) < 2:
        return []

    return sorted({
        combined[i:i + 2]
        for i in range(len(combined) - 1)
    })


def build_combinations(features: list[str]) -> list[tuple[str, ...]]:
    combinations = []

    for size in range(1, len(features) + 1):
        combinations.extend(
            itertools.combinations(features, size)
        )

    return combinations


def verify_output(
    original: pd.DataFrame,
    protected: pd.DataFrame,
    enabled_features: tuple[str, ...],
) -> None:
    if len(original) != len(protected):
        raise AssertionError("Row count changed.")

    if not original.index.equals(protected.index):
        raise AssertionError("Row order or index changed.")

    if list(original.columns) != list(protected.columns):
        raise AssertionError("Column order or names changed.")

    allowed_changes = set(enabled_features)

    if {"username", "full_name"} & allowed_changes:
        allowed_changes.update(DERIVED_FIELDS)

    for column in original.columns:
        if column not in allowed_changes:
            pd.testing.assert_series_equal(
                original[column],
                protected[column],
                check_names=True,
                check_dtype=True,
                check_exact=True,
            )


# ---------------------------------------------------------------------
# Build each individual transformation once
# ---------------------------------------------------------------------

def prepare_single_feature_outputs(
    profiles: pd.DataFrame,
) -> dict[str, pd.Series]:

    outputs: dict[str, pd.Series] = {}

    print("\nPreparing individual protection transformations...")

    # 1. Username pseudonymization
    if "username" in profiles.columns:
        print("  Preparing username protection...")

        outputs["username"] = pd.Series(
            [
                platform_scoped_alias(
                    row["username"],
                    row["platform"],
                    "username",
                )
                for _, row in profiles.iterrows()
            ],
            index=profiles.index,
            name="username",
        )

    # 2. Full-name pseudonymization
    if "full_name" in profiles.columns:
        print("  Preparing full-name protection...")

        outputs["full_name"] = pd.Series(
            [
                platform_scoped_alias(
                    row["full_name"],
                    row["platform"],
                    "full_name",
                )
                for _, row in profiles.iterrows()
            ],
            index=profiles.index,
            name="full_name",
        )

    # 3. Bio protection using the existing FA-SP v2 implementation
    if "bio" in profiles.columns:
        print("  Preparing bio protection...")

        config = FASPConfig(
            seed=SEED,
            text_column="bio",
            identity_column="identity_id",
            platform_column="platform",
            split_column="split",
            min_token_support=3,
            min_vulnerability=0.015,
            min_word_length=4,
            max_replacements=2,
            max_replacement_fraction=0.15,
            min_bio_length=20,
            require_lesk_sense=True,
            protect_title_context=True,
            protect_capitalized_words=True,
        )

        protector = FeatureAwareStylometricProtector(config=config)

        print("    Fitting on training profiles only...")
        protector.fit(profiles)

        print(
            f"    Training identities: "
            f"{protector.training_identity_count:,}"
        )
        print(
            f"    Vulnerable tokens: "
            f"{len(protector.vulnerability_scores):,}"
        )

        protected_bios = []
        changed_count = 0
        replacement_count = 0

        for index, bio in profiles["bio"].items():
            protected, audit = protector.transform_one(
                bio,
                row_key=str(index),
            )

            protected_bios.append(protected)

            if protected != bio:
                changed_count += 1

            replacement_count += len(audit)

        outputs["bio"] = pd.Series(
            protected_bios,
            index=profiles.index,
            name="bio",
        )

        print(f"    Changed bios: {changed_count:,}")
        print(f"    Replacements: {replacement_count:,}")

        # Preserve the fitted vulnerability report separately.
        report_path = OUTPUT_DIR / "vulnerability_scores.csv"
        protector.vulnerability_report().to_csv(
            report_path,
            index=False,
        )

    # 4. External URL suppression
    if "external_url" in profiles.columns:
        print("  Preparing external URL protection...")
        outputs["external_url"] = pd.Series(
            [
                None if not is_missing(value) and str(value).strip()
                else value
                for value in profiles["external_url"]
            ],
            index=profiles.index,
            name="external_url",
        )

    # 5. Location suppression
    if "location" in profiles.columns:
        print("  Preparing location protection...")
        outputs["location"] = pd.Series(
            [
                None if not is_missing(value) and str(value).strip()
                else value
                for value in profiles["location"]
            ],
            index=profiles.index,
            name="location",
        )

    # 6. Profile picture URL suppression
    if "picture_url" in profiles.columns:
        print("  Preparing profile-picture URL protection...")
        outputs["picture_url"] = pd.Series(
            [
                None if not is_missing(value) and str(value).strip()
                else value
                for value in profiles["picture_url"]
            ],
            index=profiles.index,
            name="picture_url",
        )

    return outputs


# ---------------------------------------------------------------------
# Apply one combination to the original profiles
# ---------------------------------------------------------------------

def apply_combination(
    original: pd.DataFrame,
    individual_outputs: dict[str, pd.Series],
    enabled_features: tuple[str, ...],
) -> pd.DataFrame:

    protected = original.copy(deep=True)

    for feature in enabled_features:
        if feature not in individual_outputs:
            raise ValueError(
                f"No transformation was prepared for: {feature}"
            )

        protected[feature] = individual_outputs[feature]

    # Recalculate the derived bigram field whenever username or
    # full_name has been changed. Never leave original bigrams behind.
    if (
        {"username", "full_name"} & set(enabled_features)
        and "bigrams" in protected.columns
    ):
        protected["bigrams"] = [
            make_character_bigrams(username, full_name)
            for username, full_name in zip(
                protected["username"],
                protected["full_name"],
            )
        ]

    return protected


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main() -> None:

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"LINKSOCIAL dataset not found: {INPUT_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FA-SP COMBINATORIAL PROTECTION EXPERIMENT")
    print("=" * 72)

    print(f"Input:  {INPUT_PATH}")
    print(f"Output: {OUTPUT_DIR}")

    profiles = pd.read_parquet(INPUT_PATH)

    print(f"\nProfiles: {len(profiles):,}")
    print(f"Columns: {list(profiles.columns)}")

    required = {
        "identity_id",
        "platform",
        "split",
    }

    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(
            f"Required columns missing: {sorted(missing)}"
        )

    available_features = [
        feature for feature in FEATURES
        if feature in profiles.columns
    ]

    unavailable_features = [
        feature for feature in FEATURES
        if feature not in profiles.columns
    ]

    if unavailable_features:
        print(
            "\nWARNING: These protection fields are unavailable "
            f"and will be excluded: {unavailable_features}"
        )

    if not available_features:
        raise ValueError("No protection fields are available.")

    combinations = build_combinations(available_features)

    print(f"\nAvailable protection modules: {len(available_features)}")
    print(f"Total combinations: {len(combinations)}")

    # Compute individual transformations only once.
    individual_outputs = prepare_single_feature_outputs(profiles)

    summary_rows = []

    print("\n" + "=" * 72)
    print("GENERATING COMBINATIONS")
    print("=" * 72)

    for number, combination in enumerate(combinations, start=1):

        combination_name = "__".join(combination)

        output_path = (
            OUTPUT_DIR
            / f"{combination_name}.parquet"
        )

        print(
            f"\n[{number:02d}/{len(combinations):02d}] "
            f"{combination_name}"
        )

        protected = apply_combination(
            original=profiles,
            individual_outputs=individual_outputs,
            enabled_features=combination,
        )

        verify_output(
            original=profiles,
            protected=protected,
            enabled_features=combination,
        )

        protected.to_parquet(output_path, index=False)

        changed_fields = {}

        for feature in combination:
            before = profiles[feature].fillna("").astype(str)
            after = protected[feature].fillna("").astype(str)

            changed_fields[feature] = int(
                (before != after).sum()
            )

        total_changed_profiles = int(
            profiles[list(combination)]
            .fillna("")
            .astype(str)
            .ne(
                protected[list(combination)]
                .fillna("")
                .astype(str)
            )
            .any(axis=1)
            .sum()
        )

        summary_rows.append({
            "combination": combination_name,
            "feature_count": len(combination),
            "features": json.dumps(list(combination)),
            "profiles": len(profiles),
            "profiles_with_any_selected_field_changed":
                total_changed_profiles,
            "changed_fields": json.dumps(changed_fields),
            "output_path": str(output_path),
            "verification_passed": True,
        })

        print(
            f"    Changed profiles: "
            f"{total_changed_profiles:,}/{len(profiles):,}"
        )
        print("    Verification: PASS")
        print(f"    Saved: {output_path.name}")

        del protected

    # Save experiment summary.
    summary = pd.DataFrame(summary_rows)

    summary_path = OUTPUT_DIR / "combination_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Save experiment metadata.
    manifest = {
        "experiment": "FA-SP combinatorial protection",
        "version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(INPUT_PATH),
        "output_directory": str(OUTPUT_DIR),
        "total_profiles": int(len(profiles)),
        "available_features": available_features,
        "unavailable_features": unavailable_features,
        "total_combinations": len(combinations),
        "combinations_by_size": {
            str(size): sum(
                len(combo) == size for combo in combinations
            )
            for size in range(1, len(available_features) + 1)
        },
        "derived_fields_recalculated": DERIVED_FIELDS,
        "protection_methods": {
            "username": "platform-scoped deterministic pseudonymization",
            "full_name": "platform-scoped deterministic pseudonymization",
            "bio": "FA-SP v2",
            "external_url": "suppression",
            "location": "suppression",
            "picture_url": "URL suppression only; image content unchanged",
        },
        "summary_path": str(summary_path),
        "all_combinations_verified": bool(
            summary["verification_passed"].all()
        ),
    }

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("EXPERIMENT COMPLETED")
    print("=" * 72)

    print(f"Profiles:      {len(profiles):,}")
    print(f"Features:      {len(available_features)}")
    print(f"Combinations:  {len(combinations)}")
    print(f"Summary:       {summary_path}")
    print(f"Manifest:      {manifest_path}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

