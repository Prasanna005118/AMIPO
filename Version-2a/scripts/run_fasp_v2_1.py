from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protectors.research.fasp_v2_1 import (
    FASPConfig,
    FeatureAwareStylometricProtector,
)

INPUT = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUT = ROOT / "results/protectors/research/fasp_v2_2_lexpanded_ppdb"


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(f"LINKSOCIAL profiles not found: {INPUT}")
    OUT.mkdir(parents=True, exist_ok=True)

    profiles = pd.read_parquet(INPUT)
    required = {"bio", "identity_id", "platform", "split"}
    missing = required - set(profiles.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    config = FASPConfig(
        seed=42,
        text_column="bio",
        identity_column="identity_id",
        platform_column="platform",
        split_column="split",
        min_word_length=4,
        min_token_support=3,
        vulnerability_quantile=0.80,
        max_replacements=2,
        max_replacement_fraction=0.10,
        min_bio_length=20,
        protect_capitalized_words=True,
        lexical_pairs_path="data/resources/lexpanded_ppdb/lexical_pairs.tsv",
        require_pos_match=True,
    )

    protector = FeatureAwareStylometricProtector(config)
    print("Fitting FA-SP v2.2 (Lexpanded-PPDB) on training profiles only...", flush=True)
    protector.fit(profiles)

    print("Transforming bios...", flush=True)
    protected, audit = protector.transform_with_audit(profiles)

    non_bio = [c for c in profiles.columns if c != "bio"]
    assert_frame_equal(
        profiles[non_bio],
        protected[non_bio],
        check_dtype=True,
        check_exact=True,
        check_like=False,
    )

    original = profiles["bio"].fillna("").astype(str)
    changed = protected["bio"].fillna("").astype(str) != original

    protected_path = OUT / "linksocial_profiles_protected.parquet"
    audit_path = OUT / "replacement_audit.csv"
    scores_path = OUT / "vulnerability_scores.csv"
    manifest_path = OUT / "run_manifest.json"

    protected.to_parquet(protected_path, index=False)
    audit.to_csv(audit_path, index=False)
    protector.vulnerability_report().to_csv(scores_path, index=False)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "fasp_v2_2_lexpanded_ppdb",
        "input": str(INPUT.relative_to(ROOT)),
        "output": str(protected_path.relative_to(ROOT)),
        "rows": int(len(profiles)),
        "training_rows": int((profiles["split"].astype(str).str.lower() == "train").sum()),
        "training_identities": protector.training_identity_count,
        "selected_vulnerable_tokens": len(protector.vulnerability_scores),
        "score_threshold": protector.score_threshold,
        "changed_profiles": int(changed.sum()),
        "unchanged_profiles": int((~changed).sum()),
        "changed_profile_rate": float(changed.mean()) if len(changed) else 0.0,
        "replacement_count": int(audit["replacement_count"].sum()) if not audit.empty else 0,
        "non_bio_columns_unchanged": True,
        "audit": str(audit_path.relative_to(ROOT)),
        "vulnerability_report": str(scores_path.relative_to(ROOT)),
        "protector": protector.get_statistics(),
        "limitations": [
            "Lexpanded-PPDB pairs are candidate paraphrases, not guaranteed meaning-equivalent synonyms.",
            "Contextual POS compatibility is checked; semantic equivalence is not guaranteed.",
            "This is not a formal differential-privacy mechanism.",
            "Only the bio field is transformed; other profile fields remain unchanged.",
            "Privacy effectiveness must be measured with the stylometric/cross-platform attacker."
        ]
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nArtifacts saved to: {OUT}")


if __name__ == "__main__":
    main()
