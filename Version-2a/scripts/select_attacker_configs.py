from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "results/attackers"
OUT = PROJECT_ROOT / "results/evaluation"
OUT.mkdir(parents=True, exist_ok=True)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_provenance(df, path, expected_split):
    if "split" not in df.columns:
        raise ValueError(f"{path}: missing explicit split provenance; filename alone is insufficient.")
    observed = set(df["split"].astype(str).unique())
    if observed != {expected_split}:
        raise ValueError(f"{path}: expected only {expected_split!r} rows, found {sorted(observed)}")
    if df.empty:
        raise ValueError(f"{path}: empty prediction artifact.")
    if "identity_a" not in df.columns and "pair_id" not in df.columns:
        raise ValueError(f"{path}: missing stable pair/identity provenance key.")
    key = "pair_id" if "pair_id" in df.columns else "identity_a"
    if df[key].isna().any() or df[key].duplicated().any():
        raise ValueError(f"{path}: provenance key {key!r} is null or duplicated.")


def classification_result(path):
    df = pd.read_parquet(path)
    required = {"y_true", "y_pred"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: missing {required - set(df.columns)}")
    validate_provenance(df, path, "validation")
    return {
        "metric": "macro_f1",
        "score": float(f1_score(
            df.y_true, df.y_pred, average="macro"
        )),
        "rows": len(df),
        "prediction_file": str(path),
        "prediction_sha256": file_sha256(path),
        "split_verified": "validation",
    }


def ranking_result(path, label_col, score_col, query_cols):
    df = pd.read_parquet(path)

    required = {label_col, score_col, *query_cols}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: missing {required - set(df.columns)}")
    validate_provenance(df, path, "validation")

    aps = []
    random_aps = []
    p_at_1 = []
    candidate_counts = {}
    invalid_groups = 0
    candidate_col = "identity_b" if "identity_b" in df.columns else ("profile_b" if "profile_b" in df.columns else None)

    if df[query_cols + [label_col, score_col]].isna().any().any():
        raise ValueError(f"{path}: null query, label, or score values.")
    if not set(df[label_col].astype(int).unique()).issubset({0, 1}):
        raise ValueError(f"{path}: ranking labels must be binary.")
    if not np.isfinite(df[score_col].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite ranking scores.")

    for _, group in df.groupby(query_cols, dropna=False):
        labels = group[label_col].to_numpy(dtype=int)
        scores = group[score_col].to_numpy(dtype=float)
        positives = int(labels.sum())
        if len(group) != 3 or positives != 1 or (candidate_col and group[candidate_col].duplicated().any()):
            invalid_groups += 1
            continue

        order = np.argsort(-scores, kind="stable")
        ranked = labels[order]

        cumulative = np.cumsum(ranked)
        ranks = np.arange(1, len(ranked) + 1)
        ap = float((cumulative / ranks * ranked).sum() / positives)

        n = len(ranked)
        p = positives

        # Expected AP over all uniformly random permutations.
        random_ap = sum(
            (p / n) * (j / (j + 1))
            for j in range(1, n + 1)
        ) / p

        aps.append(ap)
        random_aps.append(random_ap)
        p_at_1.append(float(ranked[0]))
        candidate_counts[n] = candidate_counts.get(n, 0) + 1

    if not aps:
        raise ValueError(f"{path}: no eligible ranking queries")

    return {
        "metric": "map",
        "score": float(np.mean(aps)),
        "random_baseline": float(np.mean(random_aps)),
        "p_at_1": float(np.mean(p_at_1)),
        "eligible_queries": len(aps),
        "invalid_query_groups": invalid_groups,
        "required_candidate_group_size": 3,
        "candidate_distribution": candidate_counts,
        "prediction_file": str(path),
        "prediction_sha256": file_sha256(path),
        "split_verified": "validation",
    }


def add_candidate(results, family, name, path, evaluator):
    path = ROOT / path

    if not path.exists():
        results.append({
            "family": family,
            "configuration": name,
            "status": "missing_validation_artifact",
            "prediction_file": str(path),
        })
        return

    try:
        result = evaluator(path)
        results.append({
            "family": family,
            "configuration": name,
            "status": "evaluated_with_verified_validation_provenance",
            **result,
        })
    except Exception as exc:
        results.append({
            "family": family,
            "configuration": name,
            "status": "evaluation_error",
            "error": str(exc),
        })


def main():
    results = []

    # 1. Stylometric: compare datasets using validation macro-F1.
    add_candidate(
        results, "stylometric", "PAN20_LinearSVM",
        "predictions/stylometric_pan20_validation.parquet",
        classification_result,
    )
    add_candidate(
        results, "stylometric", "Discord_LinearSVM",
        "predictions/stylometric_discord_validation.parquet",
        classification_result,
    )

    # 2. Metadata: select among models using validation macro-F1.
    for model in ["random_forest", "logistic", "catboost"]:
        add_candidate(
            results, "metadata", model,
            f"predictions/metadata_{model}_validation.parquet",
            classification_result,
        )

    # 3. Temporal.
    add_candidate(
        results, "temporal", "GRU",
        "predictions/temporal_gru_validation.parquet",
        classification_result,
    )

    # 4. Behavioural: available pair-classification candidates.
    add_candidate(
        results, "behavioural", "XSiteTraj_HMM_enriched",
        "predictions/behavioural_hmm_enriched_validation.parquet",
        classification_result,
    )
    add_candidate(
        results, "behavioural", "CELink_HMM_Flickr_Yelp",
        "celink/predictions/celink_behavioural_flickr_yelp_validation.parquet",
        classification_result,
    )
    add_candidate(
        results, "behavioural", "CELink_HMM_Foursquare_Twitter",
        "celink/predictions/celink_behavioural_foursquare_twitter_validation.parquet",
        classification_result,
    )

    # 5. Cross-platform: compare ranking configurations.
    add_candidate(
        results, "cross_platform", "XSiteTraj_Siamese",
        "predictions/cross_platform_siamese_validation.parquet",
        lambda p: ranking_result(
            p, "y_true", "score", ["platform_pair", "identity_a"]
        ),
    )
    add_candidate(
        results, "cross_platform", "LINKSOCIAL_CatBoost",
        "linksocial/linksocial_catboost_validation_predictions.parquet",
        lambda p: ranking_result(
            p, "label", "score", ["platform_pair", "identity_a"]
        ),
    )

    # 6. Multimodal.
    add_candidate(
        results, "multimodal", "MultiBranch_MLP",
        "predictions/multimodal_mlp_validation.parquet",
        classification_result,
    )

    # Select only among successfully evaluated candidates.
    # Behavioural is intentionally left unresolved until its
    # retrieval-based validation artifacts are available.
    selected = {}

    for family in [
        "stylometric", "metadata", "temporal",
        "cross_platform", "multimodal",
    ]:
        candidates = [
            r for r in results
            if r["family"] == family and r["status"] == "evaluated_with_verified_validation_provenance"
        ]

        if not candidates:
            selected[family] = {
                "status": "unresolved",
                "reason": "No valid validation candidates",
            }
            continue

        best = max(candidates, key=lambda r: r["score"])
        selected[family] = {
            "status": "provisional",
            "configuration": best["configuration"],
            "metric": best["metric"],
            "validation_score": best["score"],
            "prediction_file": best["prediction_file"],
        }

    selected["behavioural"] = {
        "status": "unresolved",
        "reason": (
            "Requires validation-based comparison of behavioural "
            "retrieval candidates. HMM classification results are "
            "not interchangeable with temporal fingerprint MAP."
        ),
    }

    report = {
        "selection_rule": (
            "Highest validation score within each attacker family, but only when the prediction artifact contains an explicit validation split, a unique stable pair/identity key, and a recorded SHA-256. "
            "Filename-only split inference is not accepted. Test predictions are not used for selection."
        ),
        "candidates": results,
        "selected": selected,
    }

    output = OUT / "attacker_config_selection.json"
    output.write_text(json.dumps(report, indent=2))

    pd.DataFrame(results).to_csv(
        OUT / "attacker_config_candidates.csv", index=False
    )

    print("\nVALIDATION CONFIGURATION SELECTION")
    print("=" * 72)

    for family, choice in selected.items():
        print(f"\n{family}:")
        print(json.dumps(choice, indent=2))

    print(f"\nSaved: {output}")
    print(f"Saved: {OUT / 'attacker_config_candidates.csv'}")


if __name__ == "__main__":
    main()
