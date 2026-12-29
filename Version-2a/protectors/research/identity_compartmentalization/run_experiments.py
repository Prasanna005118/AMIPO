#!/usr/bin/env python3
"""
LINKSOCIAL identity protection experiments:
  A. Selective Attribute Disclosure (SAD): one shared policy across platforms.
  B. Identity Compartmentalization (IC): platform-specific policies selected to
     reduce repeated disclosure, without using attacker scores for selection.
  C. Combined: platform-specific policies selected using an adaptive attacker
     surrogate and validation-only Pareto optimization.

All policy search uses train/validation identities. Test identities are only
used for final evaluation of selected policies.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None


SEED = 42
META = {
    "pair_id", "split", "platform_pair", "identity_a", "identity_b",
    "profile_a", "profile_b", "label", "negative_type",
}
PLATFORMS = ("googleplus", "instagram", "twitter")
ATTRS = ("username", "full_name", "bio", "location", "external_url", "picture_url")
FEATURE_GROUPS = {
    "username": [
        "username_ratio", "username_char2_jaccard", "username_char2_cosine",
        "username_token_jaccard", "username_both_present", "username_either_present",
    ],
    "full_name": [
        "full_name_ratio", "full_name_char2_jaccard", "full_name_char2_cosine",
        "full_name_token_jaccard", "full_name_both_present", "full_name_either_present",
    ],
    "bio": [
        "bio_ratio", "bio_char2_jaccard", "bio_char2_cosine",
        "bio_token_jaccard", "bio_both_present", "bio_either_present",
    ],
    "location": [
        "location_ratio", "location_char2_jaccard", "location_char2_cosine",
        "location_token_jaccard", "location_both_present", "location_either_present",
    ],
    "external_url": [
        "external_url_domain_jaccard", "external_url_domain_cosine",
        "external_url_exact_domain_match", "external_url_both_present",
        "external_url_either_present", "external_url_count_min",
        "external_url_count_max",
    ],
    "picture_url": [
        "picture_both_present", "picture_either_present", "picture_url_exact_match",
    ],
    # The supplied preparation script documents bigrams as username/full-name
    # evidence, not an independent field. We conservatively suppress this
    # derived group whenever either source field is hidden on either endpoint.
    "bigrams": [
        "bigrams_jaccard", "bigrams_cosine",
        "bigrams_both_present", "bigrams_either_present",
    ],
}
NUMERIC_FEATURES = [x for group in FEATURE_GROUPS.values() for x in group]


@dataclass(frozen=True)
class Policy:
    """Disclosure booleans per platform and attribute."""
    values: Tuple[Tuple[bool, ...], ...]

    def disclosed(self, platform: str, attr: str) -> bool:
        return self.values[PLATFORMS.index(platform)][ATTRS.index(attr)]

    def as_dict(self) -> dict:
        return {
            p: {a: bool(self.values[i][j]) for j, a in enumerate(ATTRS)}
            for i, p in enumerate(PLATFORMS)
        }

    def key(self) -> str:
        return "".join("1" if x else "0" for row in self.values for x in row)


def policy_from_bits(bits: Iterable[int]) -> Policy:
    vals = tuple(tuple(bool(v) for v in bits[i*len(ATTRS):(i+1)*len(ATTRS)])
                 for i in range(len(PLATFORMS)))
    return Policy(vals)


def uniform_policy(mask: int) -> Policy:
    bits = [(mask >> j) & 1 for j in range(len(ATTRS))]
    return policy_from_bits(bits * len(PLATFORMS))


def policy_utility(policy: Policy, profiles: pd.DataFrame) -> float:
    # Equal weight per attribute, with each platform's observed availability
    # contributing equally within that attribute.
    per_attr = []
    for attr in ATTRS:
        platform_retention = []
        for platform in PLATFORMS:
            part = profiles[profiles.platform == platform]
            present = part[attr].fillna("").astype(str).str.strip().ne("")
            original = float(present.mean()) if len(part) else 0.0
            retained = original if policy.disclosed(platform, attr) else 0.0
            platform_retention.append(retained)
        per_attr.append(float(np.mean(platform_retention)))
    return float(np.mean(per_attr))


def disclosure_overlap(policy: Policy) -> float:
    vals = []
    for i in range(len(PLATFORMS)):
        for j in range(i + 1, len(PLATFORMS)):
            a = np.asarray(policy.values[i], dtype=bool)
            b = np.asarray(policy.values[j], dtype=bool)
            union = int(np.logical_or(a, b).sum())
            vals.append(float(np.logical_and(a, b).sum() / union) if union else 1.0)
    return float(np.mean(vals))


def candidate_policies(n_random: int, seed: int) -> List[Policy]:
    rng = random.Random(seed)
    candidates = {}
    # Include all shared policies, all-retain/all-suppress, and one-platform
    # perturbations to give the search stable anchors.
    for mask in range(1 << len(ATTRS)):
        p = uniform_policy(mask)
        candidates[p.key()] = p
    all_on = [1] * len(ATTRS)
    for platform_idx in range(3):
        for mask in range(1 << len(ATTRS)):
            rows = [all_on.copy() for _ in PLATFORMS]
            rows[platform_idx] = [(mask >> j) & 1 for j in range(len(ATTRS))]
            p = policy_from_bits([v for row in rows for v in row])
            candidates[p.key()] = p
    for _ in range(n_random):
        rows = [[rng.randint(0, 1) for _ in ATTRS] for _ in PLATFORMS]
        p = policy_from_bits([v for row in rows for v in row])
        candidates[p.key()] = p
    return list(candidates.values())


def pareto_mask(utility: np.ndarray, privacy: np.ndarray) -> np.ndarray:
    """Maximize both utility and privacy (privacy = 1 - linkability)."""
    keep = np.ones(len(utility), dtype=bool)
    for i in range(len(utility)):
        dominates = (
            (utility >= utility[i] - 1e-12) &
            (privacy >= privacy[i] - 1e-12) &
            ((utility > utility[i] + 1e-12) |
             (privacy > privacy[i] + 1e-12))
        )
        if np.any(dominates):
            keep[i] = False
    return keep


def ranking_metrics(meta: pd.DataFrame, scores: np.ndarray) -> dict:
    frame = meta[["platform_pair", "profile_a", "label"]].copy()
    frame["score"] = np.asarray(scores, dtype=float)
    reciprocal = []
    top1 = []
    groups = 0
    for _, group in frame.groupby(["platform_pair", "profile_a"], sort=False):
        if len(group) != 3 or int(group.label.sum()) != 1:
            continue
        ordered = group.sort_values("score", ascending=False, kind="mergesort")
        rank = int(np.flatnonzero(ordered.label.to_numpy(dtype=int) == 1)[0] + 1)
        reciprocal.append(1.0 / rank)
        top1.append(float(rank == 1))
        groups += 1
    if not reciprocal:
        raise ValueError("No valid three-candidate ranking groups found.")
    return {
        "query_groups": groups,
        "mrr": float(np.mean(reciprocal)),
        "map": float(np.mean(reciprocal)),  # one relevant candidate per query
        "top1": float(np.mean(top1)),
        "mean_true_rank": float(np.mean(1.0 / np.asarray(reciprocal))),
    }


def binary_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    # Ranking is the primary privacy measure. Thresholded F1 is reported at a
    # fixed 0.5 only as a descriptive secondary metric; no test threshold tuning.
    pred = (scores >= 0.5).astype(int)
    return {
        "accuracy_at_0_5": float(accuracy_score(y, pred)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, pred)),
        "precision_at_0_5": float(precision_score(y, pred, zero_division=0)),
        "recall_at_0_5": float(recall_score(y, pred, zero_division=0)),
        "f1_at_0_5": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc_average_precision": float(average_precision_score(y, scores)),
    }


def make_lr() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1200, class_weight="balanced", random_state=SEED,
            solver="lbfgs",
        )),
    ])


def has_domain(value: str) -> bool:
    for item in re.split(r"[\\s,;]+", str(value or "")):
        item = item.strip().strip("()[]{}<>.,;")
        if not item:
            continue
        try:
            host = (urlparse(item if "://" in item else "//" + item).hostname or "").casefold()
            if host.startswith("www."):
                host = host[4:]
            if host:
                return True
        except ValueError:
            continue
    return False


def feature_matrix(base: pd.DataFrame, profile_lookup: Dict[str, dict],
                   policy: Policy, feature_cols: List[str]) -> pd.DataFrame:
    """Apply disclosure by vectorized masking of existing pair features.

    A field's similarity evidence is available only when both endpoints disclose
    it. Presence indicators are recomputed from visible endpoint values. The
    bigram group is conservatively hidden if username or full_name is hidden on
    either endpoint because the supplied dataset defines bigrams as derived
    username/full-name evidence.
    """
    X = base[feature_cols].copy()
    pa_keys = base["profile_a"].to_numpy()
    pb_keys = base["profile_b"].to_numpy()
    pa = [profile_lookup[k] for k in pa_keys]
    pb = [profile_lookup[k] for k in pb_keys]
    pa_platform = np.asarray([r["platform"] for r in pa], dtype=object)
    pb_platform = np.asarray([r["platform"] for r in pb], dtype=object)

    for attr in ("username", "full_name", "bio", "location", "external_url", "picture_url"):
        disclose_a = np.asarray([policy.disclosed(p, attr) for p in pa_platform], dtype=bool)
        disclose_b = np.asarray([policy.disclosed(p, attr) for p in pb_platform], dtype=bool)
        both_visible = disclose_a & disclose_b
        cols = FEATURE_GROUPS[attr]

        # Keep similarity/count evidence only when both profiles disclose field.
        similarity_cols = [c for c in cols if not c.endswith("_both_present")
                           and not c.endswith("_either_present")]
        if similarity_cols:
            X.loc[:, similarity_cols] = X[similarity_cols].to_numpy() * both_visible[:, None]

        if attr == "external_url":
            present_a = np.asarray([has_domain(r[attr]) for r in pa]) & disclose_a
            present_b = np.asarray([has_domain(r[attr]) for r in pb]) & disclose_b
        else:
            present_a = np.asarray([bool(str(r[attr] or "").strip()) for r in pa]) & disclose_a
            present_b = np.asarray([bool(str(r[attr] or "").strip()) for r in pb]) & disclose_b

        if attr in ("username", "full_name", "bio", "location"):
            X.loc[:, f"{attr}_both_present"] = (present_a & present_b).astype(np.int8)
            X.loc[:, f"{attr}_either_present"] = (present_a | present_b).astype(np.int8)
        elif attr == "external_url":
            X.loc[:, "external_url_both_present"] = (present_a & present_b).astype(np.int8)
            X.loc[:, "external_url_either_present"] = (present_a | present_b).astype(np.int8)
            # Domain counts are comparison features and were already masked.
        elif attr == "picture_url":
            X.loc[:, "picture_both_present"] = (present_a & present_b).astype(np.int8)
            X.loc[:, "picture_either_present"] = (present_a | present_b).astype(np.int8)

    bigrams_visible = (
        np.asarray([policy.disclosed(p, "username") and policy.disclosed(p, "full_name")
                    for p in pa_platform], dtype=bool)
        &
        np.asarray([policy.disclosed(p, "username") and policy.disclosed(p, "full_name")
                    for p in pb_platform], dtype=bool)
    )
    X.loc[:, FEATURE_GROUPS["bigrams"]] = (
        X[FEATURE_GROUPS["bigrams"]].to_numpy() * bigrams_visible[:, None]
    )
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def prepare_data(root: Path):
    data_dir = root / "data" / "cross_platform" / "linksocial"
    profiles = pd.read_parquet(data_dir / "profiles.parquet")
    pairs = pd.read_parquet(data_dir / "identity_pairs.parquet")
    features = pd.read_parquet(data_dir / "pair_features.parquet")
    required_profiles = {"profile_file", "platform", *ATTRS}
    required_pairs = META
    if missing := required_profiles - set(profiles.columns):
        raise ValueError(f"profiles.parquet missing columns: {sorted(missing)}")
    if missing := required_pairs - set(pairs.columns):
        raise ValueError(f"identity_pairs.parquet missing columns: {sorted(missing)}")
    if missing := META - set(features.columns):
        raise ValueError(f"pair_features.parquet missing metadata: {sorted(missing)}")
    if len(pairs) != len(features) or not pairs.pair_id.equals(features.pair_id):
        raise ValueError("identity_pairs and pair_features row alignment differs.")
    feature_cols = [c for c in features.select_dtypes(include=[np.number]).columns
                    if c not in META]
    missing_features = set(NUMERIC_FEATURES) - set(feature_cols)
    if missing_features:
        raise ValueError(f"pair_features missing expected features: {sorted(missing_features)}")
    profile_lookup = profiles.set_index("profile_file").to_dict(orient="index")
    for col in ATTRS:
        profiles[col] = profiles[col].fillna("").astype(str)
    # Refresh lookup after normalizing nulls.
    profile_lookup = profiles.set_index("profile_file").to_dict(orient="index")
    return profiles, pairs.reset_index(drop=True), features.reset_index(drop=True), profile_lookup, feature_cols


def fit_score_lr(X: pd.DataFrame, pairs: pd.DataFrame):
    tr = pairs.split.eq("train").to_numpy()
    va = pairs.split.eq("validation").to_numpy()
    model = make_lr()
    model.fit(X.loc[tr], pairs.loc[tr, "label"].to_numpy(dtype=int))
    val_scores = model.predict_proba(X.loc[va])[:, 1]
    return model, val_scores


def score_policy(policy: Policy, profiles: pd.DataFrame, pairs: pd.DataFrame,
                 features: pd.DataFrame, lookup: dict, feature_cols: list):
    X = feature_matrix(features, lookup, policy, feature_cols)
    model, val_scores = fit_score_lr(X, pairs)
    val_mask = pairs.split.eq("validation").to_numpy()
    val_meta = pairs.loc[val_mask].reset_index(drop=True)
    val_y = val_meta.label.to_numpy(dtype=int)
    ranking = ranking_metrics(val_meta, val_scores)
    binary = binary_metrics(val_y, val_scores)
    utility = policy_utility(policy, profiles)
    return {
        "policy": policy,
        "validation_scores": val_scores,
        "validation_mrr": ranking["mrr"],
        "validation_top1": ranking["top1"],
        "validation_roc_auc": binary["roc_auc"],
        "validation_pr_auc": binary["pr_auc_average_precision"],
        "utility": utility,
        "privacy_score": 1.0 - ranking["mrr"],
        "disclosure_overlap": disclosure_overlap(policy),
    }


def ic_heuristic_score(policy: Policy) -> float:
    # Lower overlap is better compartmentalization. A small penalty for very
    # uneven platform disclosure avoids policies that abandon one account.
    overlap = disclosure_overlap(policy)
    per_platform = [sum(row) / len(ATTRS) for row in policy.values]
    imbalance = float(np.std(per_platform))
    return 1.0 - overlap - 0.15 * imbalance


def result_row(item: dict, experiment: str) -> dict:
    p = item["policy"]
    return {
        "experiment": experiment,
        "policy_key": p.key(),
        "utility_retention": item["utility"],
        "validation_mrr_lr": item.get("validation_mrr"),
        "validation_top1_lr": item.get("validation_top1"),
        "validation_roc_auc_lr": item.get("validation_roc_auc"),
        "validation_pr_auc_lr": item.get("validation_pr_auc"),
        "privacy_score_lr": item.get("privacy_score"),
        "disclosure_overlap": item.get("disclosure_overlap"),
        "compartmentalization_heuristic": item.get("ic_score"),
        "policy_json": json.dumps(p.as_dict(), sort_keys=True),
    }


def pareto_finalists(items: list, limit: int) -> list:
    u = np.asarray([x["utility"] for x in items])
    p = np.asarray([x["privacy_score"] for x in items])
    keep = pareto_mask(u, p)
    front = [items[i] for i in np.flatnonzero(keep)]
    front.sort(key=lambda x: (x["utility"], x["privacy_score"]), reverse=True)
    if len(front) <= limit:
        return front
    # Preserve frontier spread by selecting evenly spaced utility positions.
    indices = np.linspace(0, len(front) - 1, limit).round().astype(int)
    chosen = [front[i] for i in sorted(set(indices))]
    # Always include the highest-utility point.
    if not any(x["utility"] == max(y["utility"] for y in chosen) for x in chosen):
        chosen[-1] = max(front, key=lambda x: x["utility"])
    return chosen


def train_catboost(X: pd.DataFrame, pairs: pd.DataFrame, thread_count: int):
    if CatBoostClassifier is None:
        raise RuntimeError("CatBoost is required for final evaluation. Install catboost.")
    tr = pairs.split.eq("train").to_numpy()
    va = pairs.split.eq("validation").to_numpy()
    model = CatBoostClassifier(
        iterations=1200, depth=6, learning_rate=0.03,
        loss_function="Logloss", eval_metric="AUC",
        auto_class_weights="Balanced", random_seed=SEED,
        allow_writing_files=False, verbose=False, thread_count=thread_count,
    )
    model.fit(
        X.loc[tr], pairs.loc[tr, "label"].to_numpy(dtype=int),
        eval_set=(X.loc[va], pairs.loc[va, "label"].to_numpy(dtype=int)),
        early_stopping_rounds=100, use_best_model=True, verbose=False,
    )
    return model


def evaluate_finalist(item: dict, profiles: pd.DataFrame, pairs: pd.DataFrame,
                      features: pd.DataFrame, lookup: dict, feature_cols: list,
                      baseline_model, thread_count: int) -> dict:
    X = feature_matrix(features, lookup, item["policy"], feature_cols)
    test_mask = pairs.split.eq("test").to_numpy()
    test_pairs = pairs.loc[test_mask].reset_index(drop=True)
    y_test = test_pairs.label.to_numpy(dtype=int)
    # Frozen attacker: original-profile CatBoost, applied to protected features.
    frozen_scores = baseline_model.predict_proba(X.loc[test_mask])[:, 1]
    frozen_rank = ranking_metrics(test_pairs, frozen_scores)
    frozen_binary = binary_metrics(y_test, frozen_scores)

    # Adaptive attacker: trained on protected train, early-stopped on protected
    # validation, then evaluated once on test.
    adaptive = train_catboost(X, pairs, thread_count)
    adaptive_scores = adaptive.predict_proba(X.loc[test_mask])[:, 1]
    adaptive_rank = ranking_metrics(test_pairs, adaptive_scores)
    adaptive_binary = binary_metrics(y_test, adaptive_scores)
    return {
        "policy": item["policy"].as_dict(),
        "policy_key": item["policy"].key(),
        "utility_retention": item["utility"],
        "disclosure_overlap": item["disclosure_overlap"],
        "frozen_attacker": {
            "ranking": frozen_rank, "binary": frozen_binary,
        },
        "adaptive_attacker": {
            "ranking": adaptive_rank, "binary": adaptive_binary,
            "best_iteration": int(adaptive.get_best_iteration()),
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--experiment", choices=("all", "sad", "ic", "combined"), default="all")
    ap.add_argument("--random-candidates", type=int, default=96,
                    help="Additional platform-specific policies for IC/combined search.")
    ap.add_argument("--finalists", type=int, default=6,
                    help="Maximum validation Pareto policies receiving CatBoost test evaluation.")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    root = args.project_root.expanduser().resolve()
    out = (args.output_dir or root / "results/protectors/identity_compartmentalization").resolve()
    out.mkdir(parents=True, exist_ok=True)
    profiles, pairs, features, lookup, feature_cols = prepare_data(root)
    print(f"Loaded {len(profiles):,} profiles, {len(pairs):,} pairs, {len(feature_cols)} features.")
    print("Splits:", pairs.split.value_counts().to_dict())
    print("CatBoost validation early stopping uses validation only; test is final-only.")

    # Baseline original-profile attacker.
    X_original = features[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    baseline_model = train_catboost(X_original, pairs, args.threads)
    base_test = pairs.split.eq("test").to_numpy()
    base_scores = baseline_model.predict_proba(X_original.loc[base_test])[:, 1]
    base_meta = pairs.loc[base_test].reset_index(drop=True)
    baseline_report = {
        "test_ranking": ranking_metrics(base_meta, base_scores),
        "test_binary": binary_metrics(base_meta.label.to_numpy(dtype=int), base_scores),
        "best_iteration": int(baseline_model.get_best_iteration()),
        "feature_count": len(feature_cols),
        "feature_columns": feature_cols,
    }
    (out / "baseline_original_catboost.json").write_text(
        json.dumps(baseline_report, indent=2), encoding="utf-8")

    experiments = ("sad", "ic", "combined") if args.experiment == "all" else (args.experiment,)
    all_summary = {"baseline": baseline_report, "experiments": {}}

    # Candidate set is shared between IC and combined to make comparison fair.
    platform_candidates = candidate_policies(args.random_candidates, SEED)
    platform_scored = None
    for experiment in experiments:
        print(f"\n=== {experiment.upper()} ===")
        if experiment == "sad":
            policies = [uniform_policy(mask) for mask in range(1 << len(ATTRS))]
        else:
            policies = platform_candidates

        if experiment in ("ic", "combined") and platform_scored is not None:
            scored = platform_scored
        else:
            scored = []
            for i, policy in enumerate(policies, 1):
                item = score_policy(policy, profiles, pairs, features, lookup, feature_cols)
                item["ic_score"] = ic_heuristic_score(policy)
                scored.append(item)
                if i % 16 == 0 or i == len(policies):
                    print(f"Scored {i}/{len(policies)} candidate policies")
            if experiment == "ic":
                platform_scored = scored

        rows = [result_row(x, experiment) for x in scored]
        search_df = pd.DataFrame(rows)
        search_df.to_csv(out / f"{experiment}_validation_search.csv", index=False)

        if experiment == "ic":
            # IC is selected using disclosure-overlap reduction and utility,
            # not attacker metrics. The attacker scores remain an evaluation.
            h = np.asarray([x["ic_score"] for x in scored])
            u = np.asarray([x["utility"] for x in scored])
            keep = pareto_mask(u, h)
            candidates = [scored[i] for i in np.flatnonzero(keep)]
            candidates.sort(key=lambda x: (x["utility"], x["ic_score"]), reverse=True)
            finalists = candidates[:args.finalists]
        else:
            finalists = pareto_finalists(scored, args.finalists)

        final_reports = []
        for j, item in enumerate(finalists, 1):
            print(f"CatBoost final evaluation {j}/{len(finalists)}: {item['policy'].key()}")
            report = evaluate_finalist(
                item, profiles, pairs, features, lookup, feature_cols,
                baseline_model, args.threads,
            )
            final_reports.append(report)

        # Pareto front from LR validation surrogate for SAD/combined; IC uses
        # overlap-vs-utility for selection but still exports attacker outcomes.
        if experiment == "ic":
            pvals = np.asarray([x["ic_score"] for x in scored])
        else:
            pvals = np.asarray([x["privacy_score"] for x in scored])
        uvals = np.asarray([x["utility"] for x in scored])
        mask = pareto_mask(uvals, pvals)
        front_rows = [rows[i] for i in np.flatnonzero(mask)]
        pd.DataFrame(front_rows).to_csv(out / f"{experiment}_pareto_frontier.csv", index=False)

        report = {
            "experiment": experiment,
            "selection_basis": (
                "disclosure_overlap_heuristic_and_utility"
                if experiment == "ic" else
                "adaptive_logistic_regression_validation_mrr_and_utility"
            ),
            "candidate_count": len(scored),
            "pareto_candidate_count": int(mask.sum()),
            "finalist_count": len(final_reports),
            "finalists_test_results": final_reports,
            "notes": [
                "Policy selection uses validation identities only.",
                "Test identities are used only for final CatBoost evaluation.",
                "Frozen attacker is trained on original train profiles and validation-stopped on original validation profiles.",
                "Adaptive attacker is trained on protected train profiles and early-stopped on protected validation profiles.",
                "Bigrams are derived username/full-name evidence; they are suppressed if either source field is hidden on either endpoint.",
                "Utility is equal-weight mean attribute availability retention across attributes and platforms.",
            ],
        }
        (out / f"{experiment}_summary.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        all_summary["experiments"][experiment] = report

    (out / "comparison_summary.json").write_text(
        json.dumps(all_summary, indent=2), encoding="utf-8")
    print("\nCompleted. Results:", out)


if __name__ == "__main__":
    main()
