
from pathlib import Path
import re
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PROFILE_FILE = ROOT / "data/cross_platform/linksocial/profiles.parquet"
OUTPUT_FILE = ROOT / "results/audits/linksocial_bigram_validation.json"


def text(value):
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, (list, tuple, set)):
        return " ".join(
            str(x).strip() for x in value if x is not None
        ).strip()

    if isinstance(value, dict):
        return " ".join(
            f"{k} {v}" for k, v in sorted(value.items())
        ).strip()

    return str(value).strip()


def clean(value):
    return re.sub(r"\s+", " ", text(value).casefold()).strip()


def is_missing(value):
    if value is None:
        return True

    if isinstance(value, (list, tuple, set, np.ndarray)):
        return False

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def reconstruct_bigrams(username, full_name):
    result = []

    for value in (username, full_name):
        if is_missing(value):
            continue

        value = text(value)

        for i in range(len(value) - 1):
            bigram = clean(value[i:i + 2])

            if bigram:
                result.append(bigram)

    return result


def normalize_original(value):
    if is_missing(value):
        return []

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = value.split()

    if not isinstance(value, (list, tuple, set, np.ndarray)):
        return []

    return [
        clean(item)
        for item in value
        if clean(item)
    ]


def main():
    df = pd.read_parquet(PROFILE_FILE)

    required = {"username", "full_name", "bigrams"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    exact_matches = 0
    mismatches = []

    for index, row in df.iterrows():
        original = normalize_original(row["bigrams"])

        rebuilt = reconstruct_bigrams(
            row["username"],
            row["full_name"],
        )

        if original == rebuilt:
            exact_matches += 1
        else:
            mismatches.append({
                "row_index": int(index),
                "identity_id": str(row.get("identity_id", "")),
                "platform": str(row.get("platform", "")),
                "username": str(row["username"]),
                "full_name": str(row["full_name"]),
                "original": original,
                "reconstructed": rebuilt,
            })

    total = len(df)

    report = {
        "profiles": total,
        "exact_matches": exact_matches,
        "mismatches": len(mismatches),
        "match_percentage": round(
            exact_matches / total * 100 if total else 0,
            4,
        ),
        "mismatch_examples": mismatches[:20],
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== BIGRAM VALIDATION ==========")
    print(f"Profiles:      {total:,}")
    print(f"Exact matches: {exact_matches:,}")
    print(f"Mismatches:    {len(mismatches):,}")
    print(
        f"Match rate:    "
        f"{report['match_percentage']:.4f}%"
    )

    for item in mismatches[:10]:
        print("\n--------------------------------------")
        print("Identity:", item["identity_id"])
        print("Platform:", item["platform"])
        print("Username:", item["username"])
        print("Full name:", item["full_name"])
        print("Original:", item["original"])
        print("Rebuilt: ", item["reconstructed"])

    print(f"\nReport saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

