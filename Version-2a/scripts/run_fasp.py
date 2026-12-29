
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protectors.research.fasp import (
    FASPConfig,
    FeatureAwareStylometricProtector,
)


SOURCE = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUTPUT = ROOT / "results/protectors/research/fasp_v1"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    config_path = ROOT / "config.yaml"
    project_config = (
        yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if config_path.exists()
        else {}
    )

    params = project_config.get("fasp", {}).get("params", {})
    config = FASPConfig(**params)

    profiles = pd.read_parquet(SOURCE)

    required = {
        "identity_id", "platform", "split", "bio"
    }
    missing = required - set(profiles.columns)
    if missing:
        raise KeyError(f"Missing columns: {sorted(missing)}")

    protector = FeatureAwareStylometricProtector(config)

    print("Fitting vulnerability scores on training profiles only...")
    protector.fit(profiles)

    print("Vulnerable tokens:", len(protector.vulnerability))

    protected, audit = protector.transform_with_audit(profiles)

    # Preserve every non-bio field.
    for column in profiles.columns:
        if column != config.text_column:
            if not profiles[column].equals(protected[column]):
                raise AssertionError(f"Non-text column changed: {column}")

    if len(profiles) != len(protected):
        raise AssertionError("Row count changed.")

    if not profiles.index.equals(protected.index):
        raise AssertionError("Row ordering changed.")

    protected_path = OUTPUT / "linksocial_profiles_protected.parquet"
    audit_path = OUTPUT / "review.csv"
    vulnerability_path = OUTPUT / "vulnerability_scores.csv"
    manifest_path = OUTPUT / "run_manifest.json"

    protected.to_parquet(protected_path, index=False)
    audit.to_csv(audit_path, index=False)
    protector.vulnerability_report().to_csv(
        vulnerability_path,
        index=False,
    )

    manifest = {
        "protector": "FA-SP v1",
        "input": str(SOURCE),
        "output": str(protected_path),
        "rows": len(profiles),
        "training_rows": int(profiles["split"].eq("train").sum()),
        "validation_rows": int(profiles["split"].eq("validation").sum()),
        "test_rows": int(profiles["split"].eq("test").sum()),
        "fitted_on": "train",
        "transformation_uses_identity_labels": False,
        "config": {
            key: value
            for key, value in vars(config).items()
        },
        "status_counts": audit["status"].value_counts().to_dict(),
        "statistics": protector.get_statistics(),
        "non_text_columns_verified": True,
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nFA-SP completed.")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

