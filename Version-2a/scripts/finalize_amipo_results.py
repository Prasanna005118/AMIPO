#!/usr/bin/env python3
"""
AMIPO Version-2a final results integrator.

Reads existing baseline/protected ILI, family scores, Phase 8 privacy evidence,
and utility diagnostics. It does NOT train attackers, rerun protectors, or
recalculate ILI. It preserves heterogeneous utility metrics and records
protocol qualifications instead of inventing a global utility score.

Run from the project root:
    python scripts/finalize_amipo_results.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/evaluation"
PHASE8 = EVAL / "phase8"
ILI_ROOT = PHASE8 / "ili_full_custom_min"
OUT = EVAL / "final_amipo"


def read_csv(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required existing result is missing: {path}")
        return pd.DataFrame()
    return pd.read_csv(path)


def read_json(path: Path, required: bool = False):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required existing result is missing: {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> int:
    global ROOT, EVAL, PHASE8, ILI_ROOT, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--ili-root", default="results/evaluation/phase8/ili_full_custom_min")
    args = parser.parse_args()
    ROOT = args.project_root.resolve()
    EVAL = ROOT / "results/evaluation"
    PHASE8 = EVAL / "phase8"
    ILI_ROOT = ROOT / args.ili_root
    OUT = EVAL / "final_amipo"
    OUT.mkdir(parents=True, exist_ok=True)

    # Existing cumulative ILI results: preserve the calculator's values.
    ili_summary_path = ILI_ROOT / "ili_scenario_comparison.csv"
    ili_summary = read_csv(ili_summary_path, required=True)
    required_ili = {"metadata_epsilon", "baseline_ili", "protected_ili", "delta"}
    missing = required_ili - set(ili_summary.columns)
    if missing:
        raise ValueError(f"{ili_summary_path} is missing columns: {sorted(missing)}")

    ili_summary["absolute_reduction_points"] = (
        ili_summary["baseline_ili"] - ili_summary["protected_ili"]
    )
    ili_summary["relative_reduction_percent"] = (
        ili_summary["absolute_reduction_points"] / ili_summary["baseline_ili"] * 100.0
    )
    ili_summary.to_csv(OUT / "overall_ili_comparison.csv", index=False)

    # Per-family protected leakage, retained separately for each epsilon.
    family_frames = []
    scenario_reports = {}
    for _, scenario in ili_summary.iterrows():
        eps = float(scenario["metadata_epsilon"])
        eps_name = f"epsilon_{str(eps).replace('.', '_')}"
        family_path = ILI_ROOT / eps_name / "ili_family_scores.csv"
        report_path = ILI_ROOT / eps_name / "ili_report.json"
        family = read_csv(family_path, required=True)
        report = read_json(report_path, required=True)

        family["metadata_epsilon"] = eps
        family["absolute_leakage_reduction"] = (
            family["baseline_normalized_leakage"]
            - family["protected_normalized_leakage"]
        )
        family["relative_leakage_reduction_percent"] = (
            family["absolute_leakage_reduction"]
            / family["baseline_normalized_leakage"].replace(0, float("nan")) * 100.0
        )
        family_frames.append(family)
        scenario_reports[str(eps)] = {
            "status": report.get("status"),
            "complete_family_coverage": report.get("complete_family_coverage"),
            "strict_protocol_homogeneity": report.get("strict_protocol_homogeneity"),
            "alpha": report.get("alpha"),
            "specialized_weights": report.get("specialized_weights"),
            "coverage": report.get("coverage"),
            "method_notes": report.get("method_notes"),
            "source_files": report.get("source_files"),
        }

    family_all = pd.concat(family_frames, ignore_index=True)
    family_all.to_csv(OUT / "family_protection_comparison.csv", index=False)

    # Existing Phase 8 utility diagnostics. Keep each measure in its native units.
    utility_path = PHASE8 / "phase8_utility_summary.csv"
    utility = read_csv(utility_path)
    if not utility.empty:
        utility.to_csv(OUT / "utility_diagnostics.csv", index=False)

    # Existing Phase 8 adaptive/frozen evidence table, if present.
    privacy_path = PHASE8 / "final" / "phase8_privacy_evidence.csv"
    privacy = read_csv(privacy_path)
    if not privacy.empty:
        privacy.to_csv(OUT / "protector_privacy_evidence.csv", index=False)

    # Preserve raw adaptive suite and temporal comparison references.
    adaptive_path = PHASE8 / "attackers" / "phase8_adaptive_attacker_suite.json"
    adaptive = read_json(adaptive_path)
    temporal_path = EVAL / "temporal_stochastic_shift_gru" / "seed_99" / "comparison.json"
    temporal = read_json(temporal_path)
    metadata_path = PHASE8 / "metadata_fa_ldp_adaptive" / "metadata_adaptive_summary.csv"
    metadata = read_csv(metadata_path)

    metadata_rows = metadata.to_dict(orient="records") if not metadata.empty else []
    utility_rows = utility.to_dict(orient="records") if not utility.empty else []
    privacy_rows = privacy.to_dict(orient="records") if not privacy.empty else []

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "AMIPO Version-2a",
        "operation": "read_existing_results_only",
        "no_attackers_trained": True,
        "no_protectors_rerun": True,
        "no_ili_recomputed": True,
        "ili_method": {
            "status": "existing_six_family_composite_with_disclosed_protocol_mix",
            "alpha": 0.5,
            "strict_protocol_homogeneity": False,
            "note": "The existing ILI values are preserved exactly; see per-scenario coverage and method notes."
        },
        "ili_scenarios": ili_summary.to_dict(orient="records"),
        "family_protection": family_all.to_dict(orient="records"),
        "scenario_protocol_audit": scenario_reports,
        "utility_diagnostics_native_units": utility_rows,
        "phase8_privacy_evidence": privacy_rows,
        "metadata_adaptive_summary": metadata_rows,
        "adaptive_attacker_suite_available": adaptive is not None,
        "temporal_stochastic_gru_comparison_available": temporal is not None,
        "sources": {
            "ili_summary": rel(ili_summary_path),
            "utility_summary": rel(utility_path),
            "privacy_evidence": rel(privacy_path),
            "adaptive_suite": rel(adaptive_path),
            "temporal_comparison": rel(temporal_path),
            "metadata_adaptive": rel(metadata_path),
        },
        "interpretation_constraints": [
            "Do not call the composite ILI protocol-homogeneous: its reports explicitly set strict_protocol_homogeneity=false.",
            "Stylometric protected leakage is held at baseline because no compatible protected PAN20/Discord evaluation is supplied.",
            "Temporal ILI uses a paired timestamp-fingerprint proxy, not the Phase 4 GRU attacker.",
            "Cross-platform ILI updates LINKSOCIAL MAP while retaining the XSiteTraj Phase 4 component.",
            "Behavioural and multimodal protected family scores come from matched Phase 8 adaptive predictions.",
            "Utility metrics remain modality-specific diagnostics; they are not a common utility-retention percentage.",
            "FA-LDP epsilon values are feature-level composed accounting values, not certified user-level differential privacy guarantees.",
            "LINKSOCIAL ranking is a three-candidate-per-query task and must not be described as unrestricted gallery retrieval."
        ]
    }

    (OUT / "final_amipo_results.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# AMIPO Version-2a — Consolidated Numerical Results",
        "",
        f"- Generated (UTC): {payload['generated_at_utc']}",
        "- Source artifacts reused; no attackers trained, no protectors rerun, no ILI recomputed.",
        "- ILI status: six-family composite with disclosed protocol mix; not protocol-homogeneous.",
        "",
        "## Overall ILI",
        "",
        "| Metadata ε | Baseline ILI | Protected ILI | Reduction (points) | Reduction (%) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, row in ili_summary.iterrows():
        lines.append(
            f"| {row['metadata_epsilon']:g} | {row['baseline_ili']:.4f} | "
            f"{row['protected_ili']:.4f} | {row['absolute_reduction_points']:.4f} | "
            f"{row['relative_reduction_percent']:.2f}% |"
        )

    lines += [
        "",
        "## Per-family leakage",
        "",
        "| ε | Family | Baseline | Protected | Reduction | Coverage |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for _, row in family_all.iterrows():
        lines.append(
            f"| {row['metadata_epsilon']:g} | {row['family']} | "
            f"{row['baseline_normalized_leakage']:.6f} | "
            f"{row['protected_normalized_leakage']:.6f} | "
            f"{row['absolute_leakage_reduction']:.6f} | "
            f"{row.get('coverage_status', '')} |"
        )

    lines += [
        "",
        "## Utility diagnostics (native units; not combined)",
        "",
    ]
    if utility.empty:
        lines.append("No utility summary CSV was found.")
    else:
        lines.append("| Protector | Available numeric measurements |")
        lines.append("|---|---|")
        for _, row in utility.iterrows():
            metrics = []
            for col, value in row.items():
                if col == "protector" or pd.isna(value):
                    continue
                metrics.append(f"{col}={value}")
            lines.append(f"| {row.get('protector', '')} | " + "; ".join(metrics) + " |")

    lines += [
        "",
        "## Existing protector privacy evidence",
        "",
    ]
    if privacy.empty:
        lines.append("No Phase 8 privacy evidence CSV was found.")
    else:
        lines.append("See `protector_privacy_evidence.csv` for the existing per-experiment metrics.")

    lines += [
        "",
        "## Protocol qualifications",
        "",
        "- Stylometric: no compatible protected PAN20/Discord evaluation; baseline retained.",
        "- Temporal: timestamp-fingerprint paired retrieval proxy, not the Phase 4 GRU task.",
        "- Cross-platform: LINKSOCIAL MAP updated; XSiteTraj Phase 4 component retained.",
        "- Behavioural and multimodal: matched adaptive Phase 8 predictions.",
        "- Utility: heterogeneous diagnostics are preserved in native units; no unsupported global utility score is calculated.",
        "- FA-LDP: reported epsilon is feature-level composition, not certified user-level DP.",
        "- LINKSOCIAL: three candidates per query; ranking results are not open-world retrieval.",
        "",
        "## Files generated",
        "",
        "- `overall_ili_comparison.csv`",
        "- `family_protection_comparison.csv`",
        "- `utility_diagnostics.csv`",
        "- `protector_privacy_evidence.csv` (when source exists)",
        "- `final_amipo_results.json`",
        "- `FINAL_AMIPO_RESULTS.md`",
        "",
    ]
    (OUT / "FINAL_AMIPO_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Consolidated AMIPO results written to: {rel(OUT)}")
    print(" - FINAL_AMIPO_RESULTS.md")
    print(" - final_amipo_results.json")
    print(" - overall_ili_comparison.csv")
    print(" - family_protection_comparison.csv")
    print(" - utility_diagnostics.csv")
    if not privacy.empty:
        print(" - protector_privacy_evidence.csv")
    print("No attackers trained. No protectors rerun. No ILI recomputed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
