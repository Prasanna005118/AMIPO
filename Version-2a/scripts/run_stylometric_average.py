from __future__ import annotations

import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from protectors.research.stylometric_average import (
    StylometricAverageProtector,
    StylometricAverageConfig,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cross_platform" / "linksocial"
OUT = ROOT / "results" / "protectors" / "research" / "stylometric_average"


def main():
    parser = argparse.ArgumentParser(
        description="Run the non-LLM feature-guided stylometric averaging protector."
    )
    parser.add_argument("--profiles", default=str(DATA / "profiles.parquet"))
    parser.add_argument("--splits", default=str(DATA / "identity_splits.parquet"))
    parser.add_argument("--text-column", default="bio")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-edits", type=int, default=3)
    args = parser.parse_args()

    profiles_path = Path(args.profiles)
    splits_path = Path(args.splits)
    profiles = pd.read_parquet(profiles_path)
    split_map = pd.read_parquet(splits_path)

    required_profiles = {"identity_id", "platform", args.text_column}
    required_splits = {"identity_id", "split"}
    if missing := required_profiles - set(profiles.columns):
        raise KeyError(f"profiles.parquet missing columns: {sorted(missing)}")
    if missing := required_splits - set(split_map.columns):
        raise KeyError(f"identity_splits.parquet missing columns: {sorted(missing)}")

    if split_map["identity_id"].duplicated().any():
        raise ValueError("identity_splits.parquet has duplicate identity_id values.")

    if "split" in profiles.columns:
        frame = profiles.copy()

        expected_splits = dict(zip(
            split_map["identity_id"],
            split_map["split"]
        ))
        expected = frame["identity_id"].map(expected_splits)

        if expected.isna().any():
            raise ValueError("Some profiles have no identity split assignment.")

        if not frame["split"].astype(str).equals(expected.astype(str)):
            raise ValueError(
                "Profile splits do not match identity_splits.parquet."
            )
    else:
        frame = profiles.merge(
            split_map[["identity_id", "split"]],
            on="identity_id",
            how="left",
            validate="many_to_one",
        )

        if frame["split"].isna().any():
            raise ValueError("Some profiles have no identity split assignment.")

    train = frame.loc[frame["split"].eq("train")].copy()
    if train.empty:
        raise ValueError("No training profiles available.")

    config = StylometricAverageConfig(
        text_column=args.text_column,
        seed=args.seed,
        max_edits_per_bio=args.max_edits,
    )
    protector = StylometricAverageProtector(config).fit(train)

    # The same training-fitted transform is applied to train/validation/test.
    # No validation/test text is used to estimate target style or feature risk.
    protected, audit = protector.transform_frame(frame)

    OUT.mkdir(parents=True, exist_ok=True)
    output_path = OUT / "linksocial_profiles_protected.parquet"
    audit_path = OUT / "transformation_audit.csv"
    state_path = OUT / "training_style_profile.json"
    report_path = OUT / "run_manifest.json"

    # Preserve the exact original profile schema; split labels are used for
    # fitting/evaluation bookkeeping but are not added to the released profiles.
    protected[profiles.columns].to_parquet(output_path, index=False)
    audit.to_csv(audit_path, index=False)
    state_path.write_text(
        json.dumps(protector.state_dict(), indent=2),
        encoding="utf-8",
    )

    # Verify that all non-text columns and row order are preserved.
    non_text_cols = [c for c in frame.columns if c != args.text_column]
    if not protected[non_text_cols].equals(frame[non_text_cols]):
        raise AssertionError("A non-text column changed during protection.")
    if len(protected) != len(profiles):
        raise AssertionError("Protected profile count differs from input.")

    summary = {
        "status": "success",
        "method": "feature_guided_stylometric_average_conservative",
        "input": str(profiles_path),
        "split_map": str(splits_path),
        "output": str(output_path),
        "audit": str(audit_path),
        "training_style_profile": str(state_path),
        "rows": len(protected),
        "training_rows": len(train),
        "training_identities": int(train["identity_id"].nunique()),
        "split_counts": frame["split"].value_counts().to_dict(),
        **protector.last_summary_,
        "non_text_columns_unchanged": True,
        "training_only_fit": True,
        "llm_used": False,
        "note": (
            "Conservative non-LLM adaptation. It only uses repeated-punctuation "
            "normalization and unambiguous contraction changes when they reduce "
            "training-referenced stylometric distance. It is not a formal DP method "
            "and is not a faithful reproduction of the full Karadzhov system."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
