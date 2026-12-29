#!/usr/bin/env python3
"""Build a six-family AMIPO ILI using the saved Phase 4/8 evaluations.

No attacker or protector is trained here. Inputs are existing evaluation artifacts.
Temporal is included using the paired timestamp-fingerprint retrieval attacker,
not the Phase-4 GRU (which consumes unchanged engineered features).
Stylometric is retained at its Phase-4 leakage in both arms because the existing
LINKSOCIAL bio protector is not a compatible PAN20/Discord evaluation.

Run from Version-2a:
python scripts/calculate_full_ili.py --temporal-query-csv results/evaluation/phase8/temporal_paired_full/temporal_paired_query_results.csv

Methodology is loaded from experiments/configs/ili_methodology.json. Existing
attacker/protector artifacts are reused; no models are trained here.

Optional:
python scripts/calculate_full_ili.py --metadata-epsilon 0.5
python scripts/calculate_full_ili.py --alpha 0.5
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return json.loads(path.read_text())


def normalized(score: float, chance: float) -> float:
    if not np.isfinite(score) or not np.isfinite(chance) or not 0 <= chance < 1:
        raise ValueError(f"Invalid score/chance pair: score={score}, chance={chance}")
    return float(np.clip((score - chance) / (1.0 - chance), 0.0, 1.0))


def ili(scores: dict[str, float], weights: dict[str, float], alpha: float):
    weighted = sum(scores[k] * weights[k] for k in weights) / sum(weights.values())
    maximum = max(scores.values())
    return {
        "ili": 100.0 * (alpha * maximum + (1.0 - alpha) * weighted),
        "maximum_component": maximum,
        "maximum_families": [k for k, v in scores.items() if abs(v - maximum) < 1e-12],
        "specialized_weighted_mean": weighted,
    }


def aggregate_artifact_family(phase4, family: str, reducer: str = "min"):
    """Aggregate normalized leakage over primary Phase-4 dataset artifacts."""
    vals = [
        float(item["normalized_leakage"])
        for item in phase4.get("artifacts", [])
        if item.get("primary", False)
        and item.get("status") == "evaluated"
        and item.get("family") == family
        and item.get("normalized_leakage") is not None
    ]
    if not vals:
        if family in phase4.get("family_scores", {}):
            return float(phase4["family_scores"][family])
        raise ValueError(f"No primary Phase-4 artifact scores for family={family}")
    if reducer == "min":
        return float(min(vals))
    if reducer == "mean":
        return float(np.mean(vals))
    if reducer == "max":
        return float(max(vals))
    raise ValueError(f"Unsupported dataset aggregation: {reducer}")


def phase4_cross_platform(phase4):
    link = xsite = None
    for item in phase4.get("artifacts", []):
        if item.get("family") != "cross_platform":
            continue
        ds = str(item.get("dataset", "")).lower()
        if ds == "linksocial":
            link = item
        elif ds == "xsitetraj":
            xsite = item
    if link is None or xsite is None:
        raise ValueError("Phase 4 must contain LINKSOCIAL and XSiteTraj cross-platform artifacts.")
    chance = float(link["baseline"])
    xsite_leak = float(xsite.get(
        "normalized_leakage",
        normalized(float(xsite["score"]), float(xsite["baseline"]))
    ))
    return chance, xsite_leak


def prediction_f1(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing predictions: {path}")
    df = pd.read_parquet(path)
    if not {"y_true", "y_pred"}.issubset(df.columns):
        raise ValueError(f"{path} must contain y_true and y_pred.")
    return float(f1_score(df.y_true.astype(int), df.y_pred.astype(int),
                           average="macro", zero_division=0)), df


def temporal_scores(csv_path: Path):
    """Use original-validation-selected Energy on both test arms.

    Random-ranking MAP chance for a query with N candidates is 1/N.
    The CSV contains one row per query/direction and its candidate_count, so
    chance is averaged over exactly the same test query rows as MAP.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing temporal paired query CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"arm", "split", "method", "average_precision", "candidate_count"}
    if not required.issubset(df.columns):
        raise ValueError(f"Temporal CSV missing columns: {sorted(required-set(df.columns))}")
    test = df[(df["split"] == "test") & (df["method"] == "energy")].copy()
    arms = {}
    for arm in ("original", "protected"):
        part = test[test["arm"] == arm]
        if part.empty:
            raise ValueError(f"No temporal test rows for arm={arm}, method=energy.")
        arms[arm] = part
    # Pair by direction and query identity; do not compare unmatched rows.
    keys = ["source_platform", "target_platform", "query_identity"]
    for arm in arms:
        if not set(keys).issubset(arms[arm].columns):
            raise ValueError("Temporal CSV lacks query identity/direction keys.")
    a = arms["original"].sort_values(keys).reset_index(drop=True)
    b = arms["protected"].sort_values(keys).reset_index(drop=True)
    if len(a) != len(b) or not a[keys].equals(b[keys]):
        raise ValueError("Original/protected temporal query rows do not align.")
    if not np.array_equal(a["candidate_count"].to_numpy(), b["candidate_count"].to_numpy()):
        raise ValueError("Temporal candidate pools differ between arms.")
    chance = float((1.0 / a["candidate_count"].astype(float)).mean())
    original_map = float(a["average_precision"].mean())
    protected_map = float(b["average_precision"].mean())
    return {
        "chance": chance,
        "original_map": original_map,
        "protected_map": protected_map,
        "original_leakage": normalized(original_map, chance),
        "protected_leakage": normalized(protected_map, chance),
        "queries": int(len(a)),
        "candidate_count_min": int(a["candidate_count"].min()),
        "candidate_count_max": int(a["candidate_count"].max()),
        "attacker": "timestamp fingerprint retrieval; Energy selected on original validation and applied to both test arms",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, default=Path("."))
    p.add_argument("--phase4-json", default="results/evaluation/phase4/attacker_evaluation.json")
    p.add_argument("--phase8-suite", default="results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json")
    p.add_argument("--phase8-attackers-dir", default="results/evaluation/phase8/attackers")
    p.add_argument("--metadata-summary", default="results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv")
    p.add_argument("--temporal-query-csv", default="results/evaluation/phase8/temporal_paired_full/temporal_paired_query_results.csv")
    p.add_argument("--metadata-epsilon", type=float, default=None,
                   help="One of 0.5, 1, 2. Default: generate all available epsilon scenarios.")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--methodology-config", default="experiments/configs/ili_methodology.json")
    p.add_argument("--output-dir", default="results/evaluation/phase8/ili_full_custom_min")
    args = p.parse_args()

    root = args.project_root.resolve()
    if not 0 <= args.alpha <= 1:
        raise ValueError("--alpha must be between 0 and 1")

    phase4 = read_json(root / args.phase4_json)
    suite = read_json(root / args.phase8_suite)
    meta_path = root / args.metadata_summary
    temporal_path = root / args.temporal_query_csv
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata summary: {meta_path}")
    meta = pd.read_csv(meta_path)
    needed = {"epsilon", "baseline_leakage_mean", "protected_leakage_mean", "n_seeds"}
    if not needed.issubset(meta.columns):
        raise ValueError(f"Metadata summary missing: {sorted(needed-set(meta.columns))}")

    methodology_path = root / args.methodology_config
    methodology = read_json(methodology_path)
    if methodology.get("normalization") != "baseline":
        raise ValueError("This calculator implements baseline normalization only.")
    aggregation = methodology.get("dataset_aggregation")
    if aggregation != "min":
        raise ValueError(f"Expected selected dataset_aggregation='min', got {aggregation!r}")
    if methodology.get("cumulative_aggregation") != "hybrid5":
        raise ValueError("Expected cumulative_aggregation='hybrid5'.")
    specialized_families = list(methodology["specialized_families"])
    weights = {k: float(v) for k, v in methodology["family_weights"].items()}
    if set(weights) != set(specialized_families):
        raise ValueError("Weight keys must exactly match specialized_families.")
    if any(v < 0 for v in weights.values()) or not np.isclose(sum(weights.values()), 1.0):
        raise ValueError("Specialized weights must be nonnegative and sum to 1.")
    alphas = [float(x) for x in methodology.get("alpha_values", np.linspace(0, 1, 11))]
    if any(not 0 <= a <= 1 for a in alphas):
        raise ValueError("Every alpha must be between 0 and 1.")

    required_families = {"stylometric", "metadata", "temporal", "behavioural", "cross_platform", "multimodal"}
    phase4_scores = {
        family: aggregate_artifact_family(phase4, family, aggregation)
        for family in required_families
        if family not in {"behavioural", "multimodal"}
    }
    # These two families are replaced below with matched Phase-8 adaptive evaluations.
    phase4_scores["behavioural"] = float(phase4["family_scores"]["behavioural"])
    phase4_scores["multimodal"] = float(phase4["family_scores"]["multimodal"])

    # Verify metadata adaptive baseline against the min-aggregated Phase-4 family score.
    if not np.allclose(meta["baseline_leakage_mean"].astype(float),
                       phase4_scores["metadata"], atol=1e-4, rtol=0):
        raise ValueError(
            "Metadata adaptive baseline does not reproduce min-aggregated Phase-4 metadata leakage."
        )

    base = phase4_scores.copy()
    prot_common = phase4_scores.copy()
    coverage = {}

    # Matched Phase 8 behavioural and multimodal adaptive prediction results.
    pred_dir = root / args.phase8_attackers_dir
    chance_macro = 1.0 / 3.0
    suite_results = suite.get("results", {})
    for family, folder, stem, result_key in [
        ("behavioural", "behavioural", "behavioural", "behavioural_continuous"),
        ("multimodal", "multimodal", "multimodal", "multimodal_embeddings"),
    ]:
        if suite_results.get(result_key, {}).get("status") != "completed":
            raise ValueError(f"Phase 8 result {result_key} is not completed.")
        orig_f1, orig_df = prediction_f1(pred_dir / folder / f"{stem}_original_test_predictions.parquet")
        prot_f1, prot_df = prediction_f1(pred_dir / folder / f"{stem}_protected_test_predictions.parquet")
        if len(orig_df) != len(prot_df) or not np.array_equal(orig_df.y_true.to_numpy(), prot_df.y_true.to_numpy()):
            raise ValueError(f"{family}: original/protected test labels do not align.")
        base[family] = normalized(orig_f1, chance_macro)
        prot_common[family] = normalized(prot_f1, chance_macro)
        coverage[family] = {
            "status": "updated_matched_adaptive_phase8",
            "metric": "normalized_macro_f1",
            "original_macro_f1": orig_f1, "protected_macro_f1": prot_f1,
            "chance_baseline": chance_macro, "n_test": int(len(orig_df)),
        }

    # Cross-platform: apply the selected minimum aggregation across LINKSOCIAL/XSiteTraj.
    ic = suite_results.get("unrestricted_ic_linksocial", {})
    if ic.get("status") != "completed":
        raise ValueError("Unrestricted IC LINKSOCIAL ranking result missing.")
    link_chance, xsite_leak = phase4_cross_platform(phase4)
    original_map = float(ic["original"]["test_ranking"]["map"])
    protected_map = float(ic["protected"]["test_ranking"]["map"])
    link_base = normalized(original_map, link_chance)
    link_prot = normalized(protected_map, link_chance)
    base["cross_platform"] = min(xsite_leak, link_base)
    prot_common["cross_platform"] = min(xsite_leak, link_prot)
    coverage["cross_platform"] = {
        "status": "updated_LINKSOCIAL_MAP_XSiteTraj_held_at_Phase4",
        "metric": "MAP", "chance_baseline": link_chance,
        "original_linksocial_leakage": link_base, "protected_linksocial_leakage": link_prot,
        "xsite_phase4_leakage": xsite_leak,
        "aggregation": "min across LINKSOCIAL and XSiteTraj",
    }

    # Temporal: paired timestamp-fingerprint retrieval attacker, fair fixed method.
    temporal = temporal_scores(temporal_path)
    base["temporal"] = temporal["original_leakage"]
    prot_common["temporal"] = temporal["protected_leakage"]
    coverage["temporal"] = {
        "status": "included_using_paired_timestamp_fingerprint_proxy_not_phase4_GRU",
        **temporal,
        "caveat": "Different attacker/task from Phase 4 temporal GRU; report as a temporal-family proxy, not a like-for-like GRU comparison.",
    }

    # Stylometric is deliberately included with no claimed improvement.
    # Existing FASP results are LINKSOCIAL bio-only, while Phase 4 uses PAN20/Discord.
    # Already min-aggregated across PAN20 and Discord from primary Phase-4 artifacts.
    base["stylometric"] = phase4_scores["stylometric"]
    prot_common["stylometric"] = phase4_scores["stylometric"]
    coverage["stylometric"] = {
        "status": "included_no_improvement_assumed",
        "original_leakage": base["stylometric"],
        "protected_leakage": prot_common["stylometric"],
        "reason": "No compatible protected PAN20/Discord result; retain baseline rather than inventing a gain.",
    }

    out_root = root / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    chosen = meta if args.metadata_epsilon is None else meta[np.isclose(meta.epsilon.astype(float), args.metadata_epsilon)]
    if chosen.empty:
        raise ValueError(f"Metadata epsilon {args.metadata_epsilon} not found in summary.")
    summary_rows = []
    all_sensitivity_rows = []

    for _, row in chosen.iterrows():
        eps = float(row["epsilon"])
        protected = prot_common.copy()
        protected["metadata"] = float(row["protected_leakage_mean"])
        scenario = f"epsilon_{str(eps).replace('.', '_')}"
        out = out_root / scenario
        out.mkdir(parents=True, exist_ok=True)

        baseline_result = ili(base, weights, args.alpha)
        protected_result = ili(protected, weights, args.alpha)
        delta = protected_result["ili"] - baseline_result["ili"]

        family_rows = []
        for family in base:
            family_rows.append({
                "family": family,
                "baseline_normalized_leakage": base[family],
                "protected_normalized_leakage": protected[family],
                "delta_protected_minus_baseline": protected[family] - base[family],
                "coverage_status": coverage.get(family, {}).get("status", "Phase4 baseline retained"),
            })
        pd.DataFrame(family_rows).to_csv(out / "ili_family_scores.csv", index=False)

        sensitivity = []
        for a in alphas:
            bi = ili(base, weights, float(a))["ili"]
            pi = ili(protected, weights, float(a))["ili"]
            sensitivity.append({"alpha": float(a), "baseline_ili": bi,
                                "protected_ili": pi, "delta": pi - bi})
        sensitivity_df = pd.DataFrame(sensitivity)
        sensitivity_df.insert(0, "metadata_epsilon", eps)
        sensitivity_df.to_csv(out / "ili_alpha_sensitivity.csv", index=False)
        all_sensitivity_rows.extend(sensitivity_df.to_dict(orient="records"))

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "SIX_FAMILY_SLOTS_PRESENT_PARTIAL_MATCHED_PROTECTED_EVIDENCE",
            "six_family_slots_present": True,
            "complete_family_coverage": False,
            "matched_protected_evidence_complete": False,
            "strict_protocol_homogeneity": False,
            "alpha": args.alpha,
            "dataset_aggregation": aggregation,
            "normalization": "baseline",
            "cumulative_aggregation": "hybrid5",
            "specialized_families": specialized_families,
            "methodology_config": args.methodology_config,
            "specialized_weights": weights,
            "metadata_epsilon": eps,
            "metadata_seed_count": int(row["n_seeds"]),
            "baseline": {**baseline_result, "family_scores": base},
            "protected": {**protected_result, "family_scores": protected},
            "delta_protected_minus_baseline": delta,
            "lower_is_better": True,
            "coverage": coverage,
            "method_notes": [
                "All six families are present in the ILI calculation.",
                "Metadata uses the five-seed adaptive FA-LDP normalized-leakage mean for the selected epsilon.",
                "Temporal uses the paired timestamp-fingerprint retrieval attacker; original-selected Energy is applied to both arms. Its random-ranking MAP chance is computed from each query's candidate_count.",
                "Temporal retrieval is not the Phase 4 GRU task. The Phase 4 GRU consumes unchanged engineered features, so the temporal value is a separately disclosed family proxy.",
                "Stylometric is retained at its Phase 4 baseline in both arms; no protected improvement is claimed because the existing LINKSOCIAL bio protector is not compatible with the PAN20/Discord Phase 4 task.",
                "Behavioural and multimodal use matched Phase 8 adaptive predictions.",
                "Dataset aggregation uses minimum normalized leakage within each family, including LINKSOCIAL and XSiteTraj for cross-platform.",
                "The ILI has six populated family slots but incomplete matched protected evidence and mixed attacker protocols. Interpret as an integrated comparative index, not a single common-attacker benchmark.",
                "The five specialized weights are user-selected and sum to one; multimodal contributes only to the six-family maximum component.",
            ],
            "source_files": [args.phase4_json, args.phase8_suite, args.metadata_summary, args.temporal_query_csv, args.methodology_config],
        }
        (out / "ili_report.json").write_text(json.dumps(report, indent=2))
        summary_rows.append({
            "metadata_epsilon": eps,
            "baseline_ili": baseline_result["ili"],
            "protected_ili": protected_result["ili"],
            "delta": delta,
            "status": report["status"],
            "output_dir": str(out.relative_to(root)),
        })
        print(f"epsilon={eps:g}: baseline ILI={baseline_result['ili']:.4f} | "
              f"protected ILI={protected_result['ili']:.4f} | delta={delta:+.4f}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df["absolute_reduction_points"] = summary_df["baseline_ili"] - summary_df["protected_ili"]
    summary_df["relative_reduction_percent"] = (
        100.0 * summary_df["absolute_reduction_points"] / summary_df["baseline_ili"]
    )
    summary_df.to_csv(out_root / "ili_scenario_comparison.csv", index=False)
    pd.DataFrame(all_sensitivity_rows).to_csv(
        out_root / "ili_alpha_sensitivity_all.csv", index=False
    )
    (out_root / "ili_methodology.json").write_text(json.dumps(methodology, indent=2))

    lines = [
        "# AMIPO Revised ILI Results", "",
        f"- Normalization: {methodology['normalization']}",
        f"- Cumulative aggregation: {methodology['cumulative_aggregation']}",
        f"- Dataset aggregation: {aggregation}",
        "- Alpha sensitivity: " + ", ".join(f"{a:.1f}" for a in alphas),
        "- Matched protected evidence complete: **No**",
        "- Strict protocol homogeneity: **No**", "",
        "## Specialized weights", "",
        "| Family | Weight |", "|---|---:|",
    ]
    lines.extend(f"| {k} | {v:.2f} |" for k, v in weights.items())
    lines += [
        "", f"## Scenario results (alpha = {args.alpha:.2f})", "",
        "| Metadata epsilon | Baseline ILI | Protected ILI | Absolute reduction | Relative reduction |",
        "|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['metadata_epsilon']:g} | {r['baseline_ili']:.4f} | "
            f"{r['protected_ili']:.4f} | {r['absolute_reduction_points']:.4f} | "
            f"{r['relative_reduction_percent']:.2f}% |"
        )
    lines += [
        "", "## Interpretation constraints", "",
        "- Six family slots are populated, but matched protected evidence is incomplete.",
        "- Temporal uses the paired timestamp-fingerprint retrieval proxy, not the Phase 4 GRU.",
        "- Stylometric protection is not demonstrated on PAN20/Discord; its protected score is retained at baseline.",
        "- Cross-platform uses minimum leakage across LINKSOCIAL and XSiteTraj.",
        "- Behavioural and multimodal use matched Phase 8 adaptive predictions.",
        "- Utility diagnostics remain modality-specific and are not combined into a global utility-retention percentage.",
        "", "No attacker or protector was trained or rerun by this calculator.",
    ]
    (out_root / "FINAL_AMIPO_ILI_RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote revised six-family ILI reports to: {out_root}")
    print("No attackers or protectors were trained or rerun.")
    print("Coverage is explicitly marked partial; inspect each ili_report.json.")


if __name__ == "__main__":
    main()
