#!/usr/bin/env python3
"""Evaluate privacy of the AMIPO Stylometric Average Protector.

Run from the AMIPO/Version-2a project root:
    python scripts/evaluate_stylometric_average_privacy.py

Uses the existing bio-only CatBoost evaluator, which reports:
- original baseline
- frozen attacker on protected test biographies
- adaptive attacker retrained on protected train biographies

Writes results to:
    results/evaluation/stylometric_average_privacy/
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

EVALUATOR = ROOT / "scripts" / "evaluate_stylometric_linkability_v2.py"
ORIGINAL = ROOT / "data" / "cross_platform" / "linksocial" / "profiles.parquet"
PROTECTED = (
    ROOT / "results" / "protectors" / "research" / "stylometric_average"
    / "linksocial_profiles_protected.parquet"
)
PAIRS = (
    ROOT / "data" / "cross_platform" / "linksocial"
    / "identity_pairs.parquet"
)
OUTPUT = ROOT / "results" / "evaluation" / "stylometric_average_privacy"

def main() -> int:
    required = {
        "existing evaluator": EVALUATOR,
        "original LINKSOCIAL profiles": ORIGINAL,
        "Average Protector output": PROTECTED,
        "LINKSOCIAL identity pairs": PAIRS,
    }
    missing = [f"{label}: {path}" for label, path in required.items() if not path.is_file()]
    if missing:
        print("ERROR: Required input file(s) not found:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        print("\nNo evaluation was run. Check the project paths.", file=sys.stderr)
        return 2

    OUTPUT.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(EVALUATOR),
        "--original", str(ORIGINAL),
        "--protected", str(PROTECTED),
        "--pairs", str(PAIRS),
        "--output", str(OUTPUT),
        "--seed", "42",
    ]

    print("Stylometric Average Protector — privacy evaluation")
    print(f"Project root : {ROOT}")
    print(f"Original     : {ORIGINAL.relative_to(ROOT)}")
    print(f"Protected    : {PROTECTED.relative_to(ROOT)}")
    print(f"Pairs        : {PAIRS.relative_to(ROOT)}")
    print(f"Output       : {OUTPUT.relative_to(ROOT)}")
    print("\nRunning existing frozen/adaptive CatBoost evaluation...\n", flush=True)

    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(
            "\nEvaluation failed. The underlying evaluator returned "
            f"exit code {result.returncode}.",
            file=sys.stderr,
        )
        return result.returncode

    print("\nEvaluation completed.")
    print(f"Inspect the metrics and predictions under: {OUTPUT}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
