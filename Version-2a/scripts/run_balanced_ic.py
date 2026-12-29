#!/usr/bin/env python3
"""
Balanced identity-compartmentalization follow-up for LINKSOCIAL.

Run from the AMIPO project root:
  python scripts/run_balanced_ic.py --project-root .

This is an add-on experiment. It reads the existing IC validation search and
comparison summary, writes to a separate output directory, and does not modify
the original SAD/IC/combined results.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_engine(project_root: Path):
    candidates = [
        project_root / "protectors/research/identity_compartmentalization/run_experiments.py",
        project_root / "run_experiments.py",
    ]
    engine_path = next((p for p in candidates if p.exists()), None)
    if engine_path is None:
        raise FileNotFoundError(
            "Could not locate protectors/research/identity_compartmentalization/"
            "run_experiments.py under --project-root."
        )
    spec = importlib.util.spec_from_file_location("amipo_identity_experiment_engine", engine_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, engine_path


def policy_from_json(engine, policy_json: str):
    data = json.loads(policy_json)
    bits = [
        int(bool(data[platform][attr]))
        for platform in engine.PLATFORMS
        for attr in engine.ATTRS
    ]
    return engine.policy_from_bits(bits)


def platform_counts(policy, engine):
    return [sum(bool(x) for x in row) for row in policy.values]


def per_pair_utility(policy, profiles, engine):
    """Equal-weight attribute availability retention over the two platforms."""
    out = {}
    for i in range(len(engine.PLATFORMS)):
        for j in range(i + 1, len(engine.PLATFORMS)):
            p1, p2 = engine.PLATFORMS[i], engine.PLATFORMS[j]
            subset = profiles[profiles.platform.isin([p1, p2])]
            vals = []
            for attr in engine.ATTRS:
                platform_vals = []
                for platform in (p1, p2):
                    part = profiles[profiles.platform == platform]
                    present = part[attr].fillna("").astype(str).str.strip().ne("")
                    availability = float(present.mean()) if len(part) else 0.0
                    retained = availability if policy.disclosed(platform, attr) else 0.0
                    platform_vals.append(retained)
                vals.append(float(np.mean(platform_vals)))
            out[f"{p1}__{p2}"] = float(np.mean(vals))
    return out


def pareto_indices(utility, heuristic):
    keep = np.ones(len(utility), dtype=bool)
    for i in range(len(utility)):
        dominates = (
            (utility >= utility[i] - 1e-12)
            & (heuristic >= heuristic[i] - 1e-12)
            & ((utility > utility[i] + 1e-12) | (heuristic > heuristic[i] + 1e-12))
        )
        if np.any(dominates):
            keep[i] = False
    return np.flatnonzero(keep)


def choose_spread(front, limit):
    front = sorted(front, key=lambda x: (x["utility"], x["heuristic"]), reverse=True)
    if len(front) <= limit:
        return front
    idx = np.linspace(0, len(front) - 1, limit).round().astype(int)
    selected = [front[i] for i in sorted(set(idx))]
    return selected


def choose_control(report, target_utility):
    finalists = report.get("finalists_test_results", [])
    if not finalists:
        return None
    # Choose by utility proximity only; do not choose using test privacy outcomes.
    return min(finalists, key=lambda x: abs(float(x["utility_retention"]) - target_utility))


def flatten_result(label, policy, utility, overlap, frozen, adaptive, engine):
    return {
        "policy_label": label,
        "policy_key": policy.key(),
        "utility_retention": float(utility),
        "disclosure_overlap": float(overlap),
        "googleplus_disclosed": platform_counts(policy, engine)[0],
        "instagram_disclosed": platform_counts(policy, engine)[1],
        "twitter_disclosed": platform_counts(policy, engine)[2],
        "frozen_mrr": frozen["ranking"]["mrr"],
        "frozen_map": frozen["ranking"]["map"],
        "frozen_top1": frozen["ranking"]["top1"],
        "adaptive_mrr": adaptive["ranking"]["mrr"],
        "adaptive_map": adaptive["ranking"]["map"],
        "adaptive_top1": adaptive["ranking"]["top1"],
        "adaptive_mean_true_rank": adaptive["ranking"]["mean_true_rank"],
        "adaptive_roc_auc": adaptive["binary"]["roc_auc"],
        "adaptive_pr_auc": adaptive["binary"]["pr_auc_average_precision"],
        "adaptive_best_iteration": adaptive.get("best_iteration"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--finalists", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-disclosed", type=int, default=3)
    ap.add_argument("--max-platform-gap", type=int, default=1)
    args = ap.parse_args()

    root = args.project_root.expanduser().resolve()
    engine, engine_path = load_engine(root)
    existing_dir = root / "results/protectors/identity_compartmentalization"
    search_path = existing_dir / "ic_validation_search.csv"
    summary_path = existing_dir / "comparison_summary.json"
    if not search_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            "Expected existing IC results at " + str(existing_dir)
            + ". Run the original experiment first; this script will not overwrite it."
        )

    out = (args.output_dir or root / "results/protectors/balanced_identity_compartmentalization").resolve()
    out.mkdir(parents=True, exist_ok=True)

    profiles, pairs, features, lookup, feature_cols = engine.prepare_data(root)
    search = pd.read_csv(search_path, dtype={"policy_key": str})
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    candidates = []
    for row in search.itertuples(index=False):
        policy = policy_from_json(engine, row.policy_json)
        counts = platform_counts(policy, engine)
        if min(counts) < args.min_disclosed:
            continue
        if max(counts) - min(counts) > args.max_platform_gap:
            continue
        # Exclude shared policies: a balanced IC policy must actually differ
        # across at least two platform disclosure masks.
        distinct_masks = len({tuple(bool(v) for v in mask) for mask in policy.values})
        if distinct_masks < 2:
            continue
        candidates.append({
            "policy": policy,
            "utility": engine.policy_utility(policy, profiles),
            "heuristic": engine.ic_heuristic_score(policy),
            "overlap": engine.disclosure_overlap(policy),
            "validation_mrr_lr": float(row.validation_mrr_lr),
            "validation_top1_lr": float(row.validation_top1_lr),
            "counts": counts,
        })

    if not candidates:
        raise RuntimeError("No candidates satisfy the balanced and differentiated IC constraints.")

    u = np.asarray([x["utility"] for x in candidates], dtype=float)
    h = np.asarray([x["heuristic"] for x in candidates], dtype=float)
    front_idx = pareto_indices(u, h)
    front = [candidates[i] for i in front_idx]
    selected = choose_spread(front, args.finalists)
    if not selected:
        raise RuntimeError("No balanced IC finalists selected.")

    # Select one saved, validation-selected control from each previous approach,
    # matching the median utility of balanced finalists as closely as possible.
    target_utility = float(np.median([x["utility"] for x in selected]))
    controls = []
    for exp, label in (("sad", "SAD_control"), ("ic", "unrestricted_IC_control"),
                       ("combined", "Combined_control")):
        chosen = choose_control(summary.get("experiments", {}).get(exp, {}), target_utility)
        if chosen:
            controls.append({
                "label": label,
                "policy": engine.policy_from_bits([
                    int(bool(chosen["policy"][platform][attr]))
                    for platform in engine.PLATFORMS for attr in engine.ATTRS
                ]),
            })

    # Include the unprotected baseline as a fixed reference.
    baseline_policy = engine.policy_from_bits([1] * (len(engine.PLATFORMS) * len(engine.ATTRS)))
    evaluations = [("Balanced_IC_" + str(i + 1), x["policy"]) for i, x in enumerate(selected)]
    evaluations.extend((x["label"], x["policy"]) for x in controls)
    evaluations.insert(0, ("Original_baseline", baseline_policy))

    # Train the original-profile attacker once. It is the frozen attacker for all policies.
    X_original = features[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    baseline_model = engine.train_catboost(X_original, pairs, args.threads)
    test_mask = pairs.split.eq("test").to_numpy()
    test_pairs = pairs.loc[test_mask].reset_index(drop=True)
    y_test = test_pairs.label.to_numpy(dtype=int)

    global_rows = []
    pair_rows = []
    detailed = []
    for index, (label, policy) in enumerate(evaluations, 1):
        print(f"[{index}/{len(evaluations)}] Evaluating {label}: {policy.key()}", flush=True)
        X = engine.feature_matrix(features, lookup, policy, feature_cols)
        frozen_scores = baseline_model.predict_proba(X.loc[test_mask])[:, 1]
        frozen = {
            "ranking": engine.ranking_metrics(test_pairs, frozen_scores),
            "binary": engine.binary_metrics(y_test, frozen_scores),
        }
        if label == "Original_baseline":
            adaptive_model = baseline_model
        else:
            adaptive_model = engine.train_catboost(X, pairs, args.threads)
        adaptive_scores = adaptive_model.predict_proba(X.loc[test_mask])[:, 1]
        adaptive = {
            "ranking": engine.ranking_metrics(test_pairs, adaptive_scores),
            "binary": engine.binary_metrics(y_test, adaptive_scores),
            "best_iteration": int(adaptive_model.get_best_iteration()),
        }
        utility = engine.policy_utility(policy, profiles)
        overlap = engine.disclosure_overlap(policy)
        global_rows.append(flatten_result(label, policy, utility, overlap, frozen, adaptive, engine))

        # Pair-specific ranking metrics and pair-specific retained utility.
        pair_utility = per_pair_utility(policy, profiles, engine)
        for pair_name in sorted(test_pairs.platform_pair.unique()):
            mask = test_pairs.platform_pair.eq(pair_name).to_numpy()
            meta = test_pairs.loc[mask].reset_index(drop=True)
            f_rank = engine.ranking_metrics(meta, frozen_scores[mask])
            a_rank = engine.ranking_metrics(meta, adaptive_scores[mask])
            pair_rows.append({
                "policy_label": label,
                "policy_key": policy.key(),
                "platform_pair": pair_name,
                "pair_utility_retention": pair_utility.get(pair_name),
                "disclosure_overlap": overlap,
                "frozen_mrr": f_rank["mrr"],
                "frozen_top1": f_rank["top1"],
                "adaptive_mrr": a_rank["mrr"],
                "adaptive_map": a_rank["map"],
                "adaptive_top1": a_rank["top1"],
                "adaptive_mean_true_rank": a_rank["mean_true_rank"],
                "query_groups": a_rank["query_groups"],
            })
        detailed.append({
            "label": label,
            "policy": policy.as_dict(),
            "policy_key": policy.key(),
            "utility_retention": utility,
            "disclosure_overlap": overlap,
            "frozen_attacker": frozen,
            "adaptive_attacker": adaptive,
            "pair_utility_retention": pair_utility,
        })

    candidates_rows = []
    for x in candidates:
        p = x["policy"]
        candidates_rows.append({
            "policy_key": p.key(),
            "utility_retention": x["utility"],
            "compartmentalization_heuristic": x["heuristic"],
            "disclosure_overlap": x["overlap"],
            "googleplus_disclosed": x["counts"][0],
            "instagram_disclosed": x["counts"][1],
            "twitter_disclosed": x["counts"][2],
            "validation_mrr_lr_descriptive_only": x["validation_mrr_lr"],
            "validation_top1_lr_descriptive_only": x["validation_top1_lr"],
            "on_utility_heuristic_pareto_frontier": bool(
                any(p.key() == candidates[i]["policy"].key() for i in front_idx)
            ),
            "selected_catboost_finalist": bool(
                any(p.key() == s["policy"].key() for s in selected)
            ),
            "policy_json": json.dumps(p.as_dict(), sort_keys=True),
        })

    pd.DataFrame(candidates_rows).sort_values(
        ["utility_retention", "compartmentalization_heuristic"], ascending=False
    ).to_csv(out / "balanced_ic_candidates.csv", index=False)
    pd.DataFrame(global_rows).to_csv(out / "balanced_ic_catboost_test.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "platform_pair_comparison.csv", index=False)

    selected_rows = []
    for x in selected:
        selected_rows.append({
            "policy_key": x["policy"].key(),
            "utility_retention": x["utility"],
            "compartmentalization_heuristic": x["heuristic"],
            "disclosure_overlap": x["overlap"],
            "googleplus_disclosed": x["counts"][0],
            "instagram_disclosed": x["counts"][1],
            "twitter_disclosed": x["counts"][2],
            "validation_mrr_lr_descriptive_only": x["validation_mrr_lr"],
            "validation_top1_lr_descriptive_only": x["validation_top1_lr"],
            "policy_json": json.dumps(x["policy"].as_dict(), sort_keys=True),
        })
    pd.DataFrame(selected_rows).to_csv(out / "balanced_ic_validation.csv", index=False)

    report = {
        "experiment": "balanced_identity_compartmentalization",
        "engine_path": str(engine_path),
        "candidate_source": "existing ic_validation_search.csv (349 candidates)",
        "constraints": {
            "minimum_disclosed_attributes_per_platform": args.min_disclosed,
            "maximum_difference_in_disclosed_attribute_counts": args.max_platform_gap,
            "platform_policies_must_not_all_be_identical": True,
        },
        "candidate_count_after_constraints": len(candidates),
        "pareto_count_utility_vs_compartmentalization_heuristic": len(front),
        "selected_balanced_finalists": len(selected),
        "control_selection": "one saved SAD, unrestricted IC, and Combined finalist each selected by nearest utility to median balanced-finalist utility; selection did not use test metrics",
        "target_utility_for_controls": target_utility,
        "test_query_groups": int(engine.ranking_metrics(test_pairs, baseline_model.predict_proba(X_original.loc[test_mask])[:, 1])["query_groups"]),
        "selection_note": "Balanced IC selection uses utility and the pre-existing disclosure-overlap heuristic only. LR validation metrics are descriptive and are not used to select policies. CatBoost test metrics are reported only after policy selection.",
        "caveats": [
            "This follow-up screens the existing 349-policy candidate pool; it is not exhaustive over all 64^3 platform-policy combinations.",
            "Utility is the existing equal-weight attribute-availability proxy, not a measure of complete profile functionality.",
            "Retrieval evaluation uses the dataset's three-candidate query groups.",
            "Results use the existing fixed split and seed; multi-seed replication and user-level confidence intervals remain future robustness checks.",
        ],
        "results": detailed,
    }
    (out / "balanced_ic_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nBalanced IC experiment complete.")
    print("Outputs:", out)
    print("Candidates:", len(candidates), "| Pareto:", len(front), "| Balanced finalists:", len(selected))
    print("CatBoost evaluations:", len(evaluations))


if __name__ == "__main__":
    main()
