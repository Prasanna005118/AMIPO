#!/usr/bin/env python3
"""
AMIPO Phase 8: consolidated, non-destructive evaluation.

This runner does NOT rerun protectors or overwrite baseline artifacts.
It computes paired utility/distortion diagnostics from the existing Phase 7
outputs and inventories existing privacy evaluations. It deliberately does
not fabricate frozen/adaptive attacker results where the current attacker
input is incompatible with the protected representation.

Run from the project root:
    python scripts/run_phase8_evaluation.py
Optional:
    python scripts/run_phase8_evaluation.py --project-root . --output results/evaluation/phase8
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_frame(root: Path, relative: str) -> pd.DataFrame | None:
    path = root / relative
    if not path.exists():
        return None
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    return None


def to_numeric_array(value: Any) -> np.ndarray:
    """Convert nested sequence values to a flat float array, tolerating object arrays."""
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=object)
    else:
        arr = np.asarray(value)
    if arr.dtype == object:
        chunks = []
        for item in arr.reshape(-1):
            try:
                chunks.append(np.asarray(item, dtype=float).reshape(-1))
            except (TypeError, ValueError):
                continue
        return np.concatenate(chunks) if chunks else np.asarray([], dtype=float)
    try:
        return arr.astype(float, copy=False).reshape(-1)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float)



def _strict_pair_frames(original: pd.DataFrame, protected: pd.DataFrame,
                        key_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not key_cols or not set(key_cols).issubset(original.columns) or not set(key_cols).issubset(protected.columns):
        raise ValueError(f"Both arms must contain all alignment keys: {key_cols}")
    if original[key_cols].isna().any().any() or protected[key_cols].isna().any().any():
        raise ValueError("Alignment keys contain null values.")
    if original.duplicated(key_cols).any() or protected.duplicated(key_cols).any():
        raise ValueError(f"Alignment keys are not unique: {key_cols}")
    a = original.sort_values(key_cols, kind="stable").reset_index(drop=True)
    b = protected.sort_values(key_cols, kind="stable").reset_index(drop=True)
    if len(a) != len(b) or not a[key_cols].equals(b[key_cols]):
        raise ValueError("Original/protected key sets differ; refusing positional comparison.")
    return a, b


def paired_sequence_metrics(original: pd.DataFrame, protected: pd.DataFrame,
                            key_cols: list[str], sequence_col: str = "features") -> dict[str, Any]:
    a, b = _strict_pair_frames(original, protected, key_cols)
    if sequence_col not in a or sequence_col not in b:
        raise ValueError(f"Missing sequence column {sequence_col!r}")
    abs_diffs, identical, shape_mismatch = [], 0, 0
    for x, y in zip(a[sequence_col], b[sequence_col]):
        xa, ya = to_numeric_array(x), to_numeric_array(y)
        if xa.shape != ya.shape:
            shape_mismatch += 1
            continue
        if xa.size == 0 or np.array_equal(xa, ya, equal_nan=True):
            identical += 1
        if xa.size:
            abs_diffs.append(np.abs(xa - ya))
    finite = np.concatenate(abs_diffs) if abs_diffs else np.array([], dtype=float)
    finite = finite[np.isfinite(finite)]
    return {"rows_compared": len(a), "identical_sequences": identical,
            "shape_mismatches": shape_mismatch,
            "mean_absolute_change": float(finite.mean()) if finite.size else None,
            "p95_absolute_change": float(np.quantile(finite, .95)) if finite.size else None,
            "changed_value_fraction": float(np.mean(finite > 1e-12)) if finite.size else None}


def timestamp_metrics(original: pd.DataFrame, protected: pd.DataFrame,
                      key_cols: list[str], sequence_col: str = "timestamps") -> dict[str, Any]:
    a, b = _strict_pair_frames(original, protected, key_cols)
    if sequence_col not in a or sequence_col not in b:
        raise ValueError(f"Missing timestamp sequence column {sequence_col!r}")
    deltas, violations, checked = [], 0, 0
    for x, y in zip(a[sequence_col], b[sequence_col]):
        xa, ya = to_numeric_array(x), to_numeric_array(y)
        if xa.size != ya.size or xa.size == 0:
            raise ValueError("Timestamp sequence shapes differ or are empty.")
        deltas.append(np.abs((ya - xa) / 1_000_000.0))
        checked += 1
        violations += int(ya.size > 1 and np.any(np.diff(ya) < 0))
    d = np.concatenate(deltas)
    return {"sequences_checked": checked, "timestamps_compared": int(d.size),
            "mean_absolute_displacement_seconds": float(d.mean()),
            "median_absolute_displacement_seconds": float(np.median(d)),
            "p95_absolute_displacement_seconds": float(np.quantile(d, .95)),
            "sequence_order_violations": violations}


def numeric_frame_utility(original: pd.DataFrame, protected: pd.DataFrame,
                          key_cols: list[str]) -> dict[str, Any]:
    a, b = _strict_pair_frames(original, protected, key_cols)
    non_features = {"label", "same_author", "y", "y_true", "y_pred",
                    "identity_a", "identity_b", "author_a", "author_b",
                    "profile_a", "profile_b", "pair_id", "record_id",
                    "platform_pair", "split", "negative_type"}
    common = [c for c in a.columns if c in b.columns and c not in set(key_cols) | non_features]
    numeric = [c for c in common if pd.api.types.is_numeric_dtype(a[c])
               and pd.api.types.is_numeric_dtype(b[c])]
    per_col = {}
    for col in numeric:
        x = pd.to_numeric(a[col], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(b[col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        if not valid.any():
            continue
        diff = y[valid] - x[valid]
        denom = float(np.sqrt(np.mean(x[valid] ** 2)))
        per_col[col] = {"mae": float(np.mean(np.abs(diff))),
                        "rmse": float(np.sqrt(np.mean(diff ** 2))),
                        "nrmse": float(np.sqrt(np.mean(diff ** 2)) / denom) if denom > 1e-12 else None,
                        "pearson": float(np.corrcoef(x[valid], y[valid])[0, 1])
                        if valid.sum() > 1 and np.std(x[valid]) > 0 and np.std(y[valid]) > 0 else None,
                        "n": int(valid.sum())}
    return {"rows_original": len(a), "rows_protected": len(b),
            "alignment_keys": key_cols, "numeric_columns_compared": numeric,
            "per_feature": per_col, "alignment_status": "exact_one_to_one"}

def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        return {"read_error": str(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--output", default="results/evaluation/phase8")
    args = ap.parse_args()
    root = Path(args.project_root).resolve()
    out = root / args.output
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "phase": 8,
        "project_root": str(root),
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "scope": "Existing artifact utility diagnostics and privacy-result inventory; no protector reruns.",
        "privacy_results": {},
        "utility": {},
        "limitations": [],
    }

    # Existing adaptive attacker outputs are the authoritative Phase 8 evidence.
    suite_path = root / "results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json"
    suite = load_json(suite_path) if suite_path.exists() else {}
    report["privacy_results"]["adaptive_attacker_suite"] = {
        "status": "loaded" if suite.get("results") else "missing",
        "source": str(suite_path.relative_to(root)) if suite_path.exists() else None,
        "results": suite.get("results", {}),
        "seed": suite.get("seed"),
        "protocol": suite.get("warning"),
    }

    # 2. Metadata FA-LDP: include the actual saved five-seed comparison artifacts.
    meta_dir = root / "results/protectors/research/metadata_fa_ldp"
    for name, path in [
        ("primary_eps_1", meta_dir / "attacker_comparison.json"),
        ("eps_0_5", meta_dir / "fa_ldp_eps_0.5/privacy_accounting.json"),
        ("eps_1", meta_dir / "fa_ldp_eps_1/privacy_accounting.json"),
        ("eps_2", meta_dir / "fa_ldp_eps_2/privacy_accounting.json"),
    ]:
        if path.exists():
            report["privacy_results"][f"metadata_fa_ldp_{name}"] = load_json(path)
    if not (meta_dir / "attacker_comparison.json").exists():
        report["limitations"].append("Metadata FA-LDP attacker comparison JSON was not found.")
    metadata_eval_dir = root / "results/evaluation/phase8/metadata_fa_ldp_adaptive"
    metadata_report = load_json(metadata_eval_dir / "metadata_adaptive_report.json")
    metadata_summary_path = metadata_eval_dir / "metadata_adaptive_summary.csv"
    report["privacy_results"]["metadata_fa_ldp_adaptive_five_seed"] = {
        "status": "loaded" if metadata_report and metadata_summary_path.exists() else "missing",
        "report": metadata_report,
        "summary_csv": str(metadata_summary_path.relative_to(root)) if metadata_summary_path.exists() else None,
        "summary_rows": pd.read_csv(metadata_summary_path).to_dict(orient="records")
            if metadata_summary_path.exists() else [],
    }
    if not metadata_summary_path.exists():
        report["limitations"].append("Five-seed adaptive metadata summary is not available.")

    # 3. Temporal utility: timestamps are the protected field. GRU feature columns
    # are not changed by this protector, so no GRU privacy claim is made.
    gru = read_frame(root, "data/sequences/xsitetraj_gru.parquet")
    temporal = read_frame(root, "results/protectors/research/temporal/xsitetraj_gru_temporal_protected.parquet")
    if gru is not None and temporal is not None and "timestamps" in gru and "timestamps" in temporal:
        report["utility"]["temporal_ar1"] = timestamp_metrics(gru, temporal, ["unified_user_id", "platform", "split"], "timestamps")
        report["privacy_results"]["temporal_ar1"] = {
            "status": "not_evaluated_by_gru_attacker",
            "reason": "The existing GRU attacker consumes features, not timestamps. Timestamp perturbation must not be presented as a GRU privacy result.",
        }
    else:
        report["limitations"].append("Temporal original/protected sequence files were not both available.")

    # 4. Behavioural utility: compare the protected 8D sequence features.
    behavioral = read_frame(root, "results/protectors/research/behavioral/xsitetraj_gru_behavioral_protected.parquet")
    if gru is not None and behavioral is not None and "features" in gru and "features" in behavioral:
        report["utility"]["behavioral_sequence"] = paired_sequence_metrics(gru, behavioral, ["unified_user_id", "platform", "split"], "features")
        report["privacy_results"]["behavioral_sequence"] = suite.get("results", {}).get(
            "behavioural_continuous", {"status": "missing_adaptive_attacker_result"}
        )
    else:
        report["limitations"].append("Behavioural original/protected sequence files were not both available.")

    # 5. Metadata utility for the actual five-seed FA-LDP sweep.
    metadata_original = read_frame(root, "data/metadata/metadata_v2.csv")
    if metadata_original is not None:
        for seed in (11, 22, 33, 44, 55):
            for eps in ("0.5", "1", "2"):
                rel = (f"results/protectors/research/metadata_fa_ldp/repeats/"
                       f"seed_{seed}/fa_ldp_eps_{eps}/metadata_v2_protected.csv")
                protected = read_frame(root, rel)
                if protected is None:
                    report["limitations"].append(f"Missing metadata utility repeat: {rel}")
                    continue
                keys = [c for c in ("pair_id", "split", "label", "identity_a",
                                    "identity_b", "platform_pair") if c in metadata_original and c in protected]
                if "pair_id" not in keys:
                    raise ValueError(f"{rel}: paired metadata utility requires pair_id.")
                report["utility"][f"metadata_fa_ldp_seed_{seed}_eps_{eps}"] = numeric_frame_utility(
                    metadata_original, protected, keys
                )

    # 6. Unrestricted IC: compare precomputed pair-feature tables.
    pair_base = read_frame(root, "data/cross_platform/linksocial/pair_features.parquet")
    pair_ic = read_frame(root, "results/protectors/research/cross_platform/linksocial_pair_features_ic_protected.parquet")
    if pair_base is not None and pair_ic is not None:
        report["utility"]["unrestricted_ic_pair_features"] = numeric_frame_utility(
            pair_base, pair_ic, ["pair_id", "platform_pair", "identity_a", "identity_b", "split"]
        )
        report["privacy_results"]["unrestricted_ic"] = suite.get("results", {}).get(
            "unrestricted_ic_linksocial", {"status": "missing_adaptive_attacker_result"}
        )
    else:
        report["limitations"].append("LINKSOCIAL baseline/protected pair-feature tables were not both available.")

    # 7. Multimodal representation integrity and utility diagnostics.
    mm = read_frame(root, "results/protectors/research/multimodal/xsitetraj_multimodal_representations_protected.parquet")
    if mm is not None:
        emb_cols = [c for c in mm.columns if c.startswith("protected_multimodal_")]
        if emb_cols:
            z = mm[emb_cols].to_numpy(dtype=float)
            std = np.nanstd(z, axis=0)
            report["utility"]["multimodal_encoder"] = {
                "rows": int(len(mm)),
                "embedding_dimensions": int(len(emb_cols)),
                "finite_fraction": float(np.isfinite(z).mean()),
                "zero_fraction": float(np.isclose(z, 0).mean()),
                "dead_dimensions": int(np.sum(std < 1e-8)),
                "mean_dimension_std": float(np.nanmean(std)),
                "split_counts": {str(k): int(v) for k, v in mm["split"].value_counts().items()}
                    if "split" in mm else {},
            }
        adaptive = suite.get("results", {}).get("multimodal_embeddings", {})
        report["privacy_results"]["multimodal_encoder"] = adaptive or {
            "status": "missing_adaptive_attacker_result"
        }
    else:
        report["limitations"].append("Protected multimodal representation file was not found.")

    # 8. Cross-platform XSiteTraj protected pair table inventory.
    xpair = read_frame(root, "results/protectors/research/cross_platform/xsitetraj_pairs_protected.parquet")
    if xpair is not None:
        report["privacy_results"]["xsitetraj_cross_platform_protection"] = {
            "status": "protected_pair_artifact_present_no_matched_attacker_result",
            "protected_rows": int(len(xpair)),
            "protected_columns": xpair.columns.tolist(),
            "reason": "The adaptive Unrestricted-IC result is for LINKSOCIAL and is not transferable to the separate XSiteTraj pair task.",
        }

    report["limitations"].extend([
        "This runner does not retrain or evaluate attackers; it prevents invalid privacy claims caused by incompatible input representations.",
        "Frozen and adaptive attacker results must be produced by matched attacker pipelines using identical train/validation/test identities and pair/query construction.",
        "A missing or failed adaptive result is reported as missing; no privacy benefit is inferred from utility-only diagnostics.",
        "FA-LDP epsilon values are feature-level composed values from the existing privacy-accounting artifacts; do not describe them as certified user-level differential privacy.",
        "The LINKSOCIAL ranking task has three candidates per query; report MAP/MRR/Precision@1 with query coverage, not as unrestricted large-gallery retrieval.",
    ])

    # Machine-readable outputs.
    (out / "phase8_report.json").write_text(json.dumps(report, indent=2, default=str))
    rows = []
    for family, metrics in report["utility"].items():
        row = {"protector": family}
        if isinstance(metrics, dict):
            for key in ("mean_absolute_displacement_seconds", "median_absolute_displacement_seconds",
                        "p95_absolute_displacement_seconds", "mean_absolute_change",
                        "p95_absolute_change", "changed_value_fraction",
                        "finite_fraction", "zero_fraction", "dead_dimensions",
                        "embedding_dimensions", "rows"):
                if key in metrics:
                    row[key] = metrics[key]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "phase8_utility_summary.csv", index=False)

    md = [
        "# AMIPO Phase 8 Evaluation",
        "",
        f"- Generated: {report['generated_at_utc']}",
        "- Existing protectors were not rerun.",
        "- Baseline artifacts were not modified.",
        "",
        "## Utility diagnostics",
        "",
        "| Protector | Available measurements |",
        "|---|---|",
    ]
    for family, metrics in report["utility"].items():
        if isinstance(metrics, dict):
            vals = ", ".join(f"{k}={v}" for k, v in metrics.items()
                             if k in ("mean_absolute_displacement_seconds", "p95_absolute_displacement_seconds",
                                      "mean_absolute_change", "changed_value_fraction",
                                      "dead_dimensions", "embedding_dimensions"))
            md.append(f"| {family} | {vals or 'See JSON/CSV'} |")
    md += ["", "## Privacy evaluation status", ""]
    for family, result in report["privacy_results"].items():
        status = result.get("status", "existing result") if isinstance(result, dict) else "existing result"
        md.append(f"- **{family}:** {status}")
    md += ["", "## Limitations and required follow-up", ""]
    md.extend(f"- {item}" for item in report["limitations"])
    (out / "PHASE8_REPORT.md").write_text("\n".join(md) + "\n")

    print(f"Phase 8 diagnostics written to: {out}")
    print(f"  - {out / 'PHASE8_REPORT.md'}")
    print(f"  - {out / 'phase8_report.json'}")
    print(f"  - {out / 'phase8_utility_summary.csv'}")
    print("No protector was rerun. No baseline artifact was overwritten.")


if __name__ == "__main__":
    main()
