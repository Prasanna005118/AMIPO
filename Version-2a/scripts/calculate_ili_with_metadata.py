#!/usr/bin/env python3
"""Recalculate Phase 8 ILI under three metadata FA-LDP epsilon scenarios.

Reads existing Phase 4/8 artifacts and the five-seed metadata evaluation.
Does not train models or rerun protectors. Writes separate scenario outputs;
does not overwrite the existing results/evaluation/phase8/ili directory.
"""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def normalized(score, chance):
    if not np.isfinite(score) or not np.isfinite(chance) or chance >= 1:
        raise ValueError(f"Invalid score/chance: {score}, {chance}")
    return float(np.clip((score - chance) / (1.0 - chance), 0.0, 1.0))


def macro_f1_from_predictions(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing Phase 8 predictions: {path}")
    df = pd.read_parquet(path)
    if not {"y_true", "y_pred"}.issubset(df.columns):
        raise ValueError(f"{path} must contain y_true and y_pred")
    return (float(f1_score(df.y_true.astype(int), df.y_pred.astype(int),
                           average="macro", zero_division=0)), df)


def ili(scores, weights, alpha):
    missing = [k for k in weights if k not in scores]
    if missing:
        raise ValueError(f"Missing specialized scores: {missing}")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Specialized weights must sum to > 0")
    weighted = sum(scores[k] * weights[k] for k in weights) / total
    maximum = max(scores.values())
    max_families = [k for k, v in scores.items() if abs(v-maximum) < 1e-12]
    return {"ili": 100.0 * (alpha * maximum + (1-alpha) * weighted),
            "maximum_component": maximum,
            "maximum_families": max_families,
            "specialized_weighted_mean": weighted}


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
        raise ValueError("Phase 4 must contain LINKSOCIAL and XSiteTraj cross-platform artifacts")
    chance = float(link["baseline"])
    xsite_leak = float(xsite.get(
        "normalized_leakage",
        normalized(float(xsite["score"]), float(xsite["baseline"]))
    ))
    link_phase4 = float(link.get(
        "normalized_leakage",
        normalized(float(link["score"]), chance)
    ))
    return chance, xsite_leak, max(xsite_leak, link_phase4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path("."))
    ap.add_argument("--phase4-json", default="results/evaluation/phase4/attacker_evaluation.json")
    ap.add_argument("--phase8-suite", default="results/evaluation/phase8/attackers/phase8_adaptive_attacker_suite.json")
    ap.add_argument("--phase8-attackers-dir", default="results/evaluation/phase8/attackers")
    ap.add_argument("--metadata-summary", default="results/evaluation/phase8/metadata_fa_ldp_adaptive/metadata_adaptive_summary.csv")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--output-dir", default="results/evaluation/phase8/ili_metadata_scenarios")
    args = ap.parse_args()

    root = args.project_root.resolve()
    phase4 = read_json(root / args.phase4_json)
    suite = read_json(root / args.phase8_suite)
    summary_path = root / args.metadata_summary
    if not summary_path.exists():
        raise FileNotFoundError(f"Run evaluate_metadata_fa_ldp.py first: {summary_path}")
    meta = pd.read_csv(summary_path)
    required = {"epsilon", "baseline_leakage_mean", "protected_leakage_mean",
                "delta_mean", "n_seeds"}
    if not required.issubset(meta.columns):
        raise ValueError(f"Metadata summary missing columns: {sorted(required-set(meta.columns))}")
    if not 0 <= args.alpha <= 1:
        raise ValueError("--alpha must be between 0 and 1")

    phase4_scores = {k: float(v) for k, v in phase4["family_scores"].items()}
    alpha_rows = phase4.get("alpha_sweep") or []
    if not alpha_rows:
        raise ValueError("Phase 4 alpha_sweep missing; cannot recover specialized weights")
    weights = {k: float(v) for k, v in alpha_rows[0]["specialized_weights"].items()}
    if "metadata" not in weights:
        raise ValueError("Metadata is not a specialized ILI family in Phase 4 weights")

    base = phase4_scores.copy()
    common_protected = phase4_scores.copy()
    coverage = {}
    pred_dir = root / args.phase8_attackers_dir
    suite_results = suite.get("results", {})
    chance_macro = 1.0 / 3.0

    # Matched adaptive Phase 8 behavioural and multimodal comparisons.
    for family, folder, stem, key in [
        ("behavioural", "behavioural", "behavioural", "behavioural_continuous"),
        ("multimodal", "multimodal", "multimodal", "multimodal_embeddings")
    ]:
        result = suite_results.get(key, {})
        if result.get("status") != "completed":
            raise ValueError(f"Required Phase 8 result {key} is not completed")
        op = pred_dir / folder / f"{stem}_original_test_predictions.parquet"
        pp = pred_dir / folder / f"{stem}_protected_test_predictions.parquet"
        of1, odf = macro_f1_from_predictions(op)
        pf1, pdf = macro_f1_from_predictions(pp)
        if len(odf) != len(pdf) or not np.array_equal(odf.y_true.to_numpy(), pdf.y_true.to_numpy()):
            raise ValueError(f"{family}: original/protected test labels do not align")
        base[family] = normalized(of1, chance_macro)
        common_protected[family] = normalized(pf1, chance_macro)
        coverage[family] = {
            "status": "updated_from_matched_phase8_predictions",
            "metric": "macro_f1", "chance_baseline": chance_macro,
            "original_macro_f1": of1, "protected_macro_f1": pf1,
            "n_test": int(len(odf))
        }

    # Cross-platform: Phase 4 aggregation is max across datasets.
    ic = suite_results.get("unrestricted_ic_linksocial", {})
    if ic.get("status") != "completed":
        raise ValueError("Unrestricted IC LINKSOCIAL ranking result missing")
    link_chance, xsite_leak, phase4_cross_max = phase4_cross_platform(phase4)
    original_map = float(ic["original"]["test_ranking"]["map"])
    protected_map = float(ic["protected"]["test_ranking"]["map"])
    link_base = normalized(original_map, link_chance)
    link_prot = normalized(protected_map, link_chance)
    base["cross_platform"] = max(xsite_leak, link_base)
    common_protected["cross_platform"] = max(xsite_leak, link_prot)
    coverage["cross_platform"] = {
        "status": "updated_LINKSOCIAL_component_XSiteTraj_held_at_Phase4",
        "metric": "MAP", "chance_baseline": link_chance,
        "original_map": original_map, "protected_map": protected_map,
        "xsite_phase4_normalized_leakage": xsite_leak,
        "original_linksocial_normalized_leakage": link_base,
        "protected_linksocial_normalized_leakage": link_prot,
        "aggregation": "max across LINKSOCIAL and unchanged XSiteTraj Phase4 component"
    }

    # Stylometric and temporal remain held; metadata is replaced per epsilon below.
    coverage["stylometric"] = {"status": "held_at_Phase4_baseline_no_compatible_protected_result"}
    coverage["temporal"] = {"status": "held_at_Phase4_baseline_no_compatible_protected_result"}

    # Verify that the five-seed original baseline reproduces the Phase 4 metadata score.
    baseline_rows = meta["baseline_leakage_mean"].astype(float)
    if not np.allclose(baseline_rows.to_numpy(), phase4_scores["metadata"], atol=1e-4, rtol=0):
        raise ValueError(
            "Five-seed adaptive baseline does not reproduce Phase 4 metadata leakage "
            f"({baseline_rows.tolist()} vs {phase4_scores['metadata']}); refusing ILI update."
        )

    out_root = root / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    scenario_summary = []
    for _, row in meta.iterrows():
        eps = str(row["epsilon"])
        prot = common_protected.copy()
        prot["metadata"] = float(row["protected_leakage_mean"])
        scenario_coverage = dict(coverage)
        scenario_coverage["metadata"] = {
            "status": "updated_from_five_seed_adaptive_FA_LDP",
            "epsilon": float(eps),
            "metric": "normalized_macro_f1_leakage",
            "baseline_mean": float(row["baseline_leakage_mean"]),
            "protected_mean": float(row["protected_leakage_mean"]),
            "delta_mean": float(row["delta_mean"]),
            "n_protector_seeds": int(row["n_seeds"]),
            "aggregation": "arithmetic mean of five seed-specific normalized leakage values",
            "attacker_selection": "best validation macro-F1 independently per seed and arm"
        }

        bres = ili(base, weights, args.alpha)
        pres = ili(prot, weights, args.alpha)
        delta = pres["ili"] - bres["ili"]
        scenario_dir = out_root / f"epsilon_{eps.replace('.', '_')}"
        scenario_dir.mkdir(parents=True, exist_ok=True)

        family_rows = []
        for fam in base:
            family_rows.append({
                "family": fam,
                "matched_baseline_normalized_leakage": base[fam],
                "protected_or_held_normalized_leakage": prot[fam],
                "delta_protected_minus_baseline": prot[fam] - base[fam],
                "coverage_status": scenario_coverage.get(fam, {}).get("status", "unknown")
            })
        pd.DataFrame(family_rows).to_csv(scenario_dir / "ili_family_scores.csv", index=False)

        sensitivity = []
        for a in np.linspace(0, 1, 11):
            bi = ili(base, weights, float(a))["ili"]
            pi = ili(prot, weights, float(a))["ili"]
            sensitivity.append({"alpha": float(a), "matched_baseline_ili": bi,
                                "protected_partial_ili": pi,
                                "delta_protected_minus_baseline": pi-bi})
        pd.DataFrame(sensitivity).to_csv(scenario_dir / "ili_alpha_sensitivity.csv", index=False)

        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PROVISIONAL_PARTIAL_ILI",
            "complete": False,
            "scenario": {"metadata_fa_ldp_epsilon": float(eps), "metadata_seed_count": int(row["n_seeds"])},
            "method": (
                "Phase 4 normalized-leakage family aggregation; matched Phase 8 adaptive "
                "behavioural and multimodal predictions; LINKSOCIAL MAP with Phase 4 XSiteTraj "
                "component aggregated by max; metadata replaced by five-seed adaptive FA-LDP "
                "mean; stylometric and temporal held at Phase 4 values."
            ),
            "alpha": float(args.alpha),
            "dataset_aggregation": phase4.get("dataset_aggregation"),
            "specialized_weights": weights,
            "matched_baseline": {**bres, "family_scores": base},
            "protected_partial": {**pres, "family_scores": prot},
            "delta_protected_minus_baseline": delta,
            "lower_is_better": True,
            "coverage": scenario_coverage,
            "source_files": [args.phase4_json, args.phase8_suite, args.metadata_summary],
            "limitations": [
                "This is not a complete all-family ILI: stylometric and temporal protected scores remain unavailable under compatible ILI protocols.",
                "Five protector seeds share one underlying test split; their mean and standard deviation describe perturbation variability, not five independent test cohorts.",
                "The result is conditional on the existing Phase 8 attacker protocols and Phase 4 family aggregation."
            ]
        }
        (scenario_dir / "ili_report.json").write_text(json.dumps(report, indent=2))
        scenario_summary.append({
            "epsilon": float(eps), "baseline_ili": bres["ili"],
            "protected_partial_ili": pres["ili"], "delta": delta,
            "metadata_protected_leakage_mean": float(row["protected_leakage_mean"]),
            "metadata_leakage_sd_across_seeds": float(row.get("protected_leakage_sd", np.nan)),
            "status": report["status"], "output_dir": str(scenario_dir.relative_to(root))
        })
        print(f"epsilon={eps}: baseline ILI={bres['ili']:.4f}, "
              f"protected partial ILI={pres['ili']:.4f}, delta={delta:+.4f}")

    pd.DataFrame(scenario_summary).to_csv(out_root / "ili_metadata_scenario_comparison.csv", index=False)
    print(f"\nScenario reports written to: {out_root}")
    print("Status: PROVISIONAL_PARTIAL_ILI — stylometric and temporal remain outstanding.")


if __name__ == "__main__":
    main()
