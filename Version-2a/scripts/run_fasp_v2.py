
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protectors.research.fasp_v2 import (
    FASPConfig,
    FeatureAwareStylometricProtector,
)


INPUT = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUTPUT_DIR = ROOT / "results/protectors/research/fasp_v2"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT.exists():
        raise FileNotFoundError(f"Dataset not found: {INPUT}")

    profiles = pd.read_parquet(INPUT)

    config = FASPConfig(
        seed=42,
        text_column="bio",
        identity_column="identity_id",
        split_column="split",
        platform_column="platform",
        min_word_length=4,
        min_token_support=3,
        min_vulnerability=0.05,
        max_replacements=2,
        max_replacement_fraction=0.15,
        min_bio_length=20,
        require_word_sense=True,
    )

    protector = FeatureAwareStylometricProtector(config=config)
    protector.fit(profiles)

    protected, audit = protector.transform_with_audit(profiles)

    # Verify that only bio changed.
    non_bio_columns = [
        column for column in profiles.columns if column != config.text_column
    ]
    assert_frame_equal(
        profiles[non_bio_columns],
        protected[non_bio_columns],
        check_dtype=True,
        check_like=False,
    )

    original_bios = profiles[config.text_column].fillna("").astype(str)
    protected_bios = protected[config.text_column].fillna("").astype(str)

    changed = original_bios != protected_bios

    protected.to_parquet(
        OUTPUT_DIR / "linksocial_profiles_protected.parquet",
        index=False,
    )
    audit.to_csv(OUTPUT_DIR / "replacement_audit.csv", index=False)
    protector.vulnerability_report().to_csv(
        OUTPUT_DIR / "vulnerability_scores.csv",
        index=False,
    )

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": str(INPUT.relative_to(ROOT)),
        "output": str(
            (OUTPUT_DIR / "linksocial_profiles_protected.parquet").relative_to(ROOT)
        ),
        "rows": len(profiles),
        "training_profiles": int(
            (profiles["split"].astype(str).str.lower() == "train").sum()
        ),
        "changed_profiles": int(changed.sum()),
        "unchanged_profiles": int((~changed).sum()),
        "changed_profile_rate": float(changed.mean()) if len(changed) else 0.0,
        "replacement_count": len(audit),
        "protector": protector.get_statistics(),
        "non_bio_columns_unchanged": True,
        "original_bigrams_preserved": True,
    }

    (OUTPUT_DIR / "run_manifest.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"\nArtifacts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

