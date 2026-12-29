#!/usr/bin/env python3
"""Evaluate saved metadata FA-LDP models; no protector rerun or model fitting."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

SEEDS = [11, 22, 33, 44, 55]
EPS = ["0.5", "1", "2"]
MODELS = ["catboost", "logistic_regression", "random_forest"]
REQUIRED_IDCOLS = {"pair_id", "split", "label"}

OPTIONAL_IDCOLS = {
    "identity_a",
    "identity_b",
    "profile_a",
    "profile_b",
    "platform_pair",
}

IDCOLS = REQUIRED_IDCOLS | OPTIONAL_IDCOLS

def load_model(path, name):
    if name == "catboost":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier()
        m.load_model(str(path))
        return m
    import joblib
    return joblib.load(path)

def paths(project, seed, arm, name):
    root = project / "results/protectors/research/metadata_fa_ldp"
    mp = root / "repeats" / f"seed_{seed}" / "models" / arm
    mf = {"catboost":"catboost.cbm", "logistic_regression":"logistic_regression.joblib",
          "random_forest":"random_forest.joblib"}[name]
    dp = project / "data/metadata/metadata_v2.csv" if arm == "original_baseline" else (
        root / "repeats" / f"seed_{seed}" / arm / "metadata_v2_protected.csv")
    return mp / mf, dp

def load_data(path):
    d = pd.read_csv(path)
    if not REQUIRED_IDCOLS.issubset(d.columns):
        raise ValueError(f"{path}: expected pair_id, split, label")
    if d.pair_id.isna().any() or d.pair_id.duplicated().any():
        raise ValueError(f"{path}: pair_id must be present and unique.")
    if d[["pair_id", "split", "label"]].isna().any().any():
        raise ValueError(f"{path}: pair identity/split/label contains nulls.")
    features = [c for c in d.columns if c not in IDCOLS]
    if not features:
        raise ValueError(f"{path}: no feature columns found.")
    if not all(pd.api.types.is_numeric_dtype(d[c]) for c in features):
        raise ValueError(f"{path}: non-numeric model feature found.")
    if not np.isfinite(d[features].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: feature values contain NaN or infinity.")
    if set(d.split.astype(str).unique()) != {"train", "validation", "test"}:
        raise ValueError(f"{path}: unexpected split set.")
    return d, features

def metrics(model, d, features):
    y = d.label.astype(int).to_numpy()
    pred = np.asarray(model.predict(d[features])).reshape(-1).astype(int)
    return {"y":y, "pred":pred, "n":len(y),
            "macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),
            "binary_f1":float(f1_score(y,pred,average="binary",zero_division=0)),
            "accuracy":float(accuracy_score(y,pred)),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0))}

def leakage(macro, y):
    counts = np.bincount(y, minlength=2)
    majority = int(np.argmax(counts))
    prior = float(f1_score(y, np.full(len(y), majority), average="macro", zero_division=0))
    return prior, float((macro-prior)/(1-prior)) if prior < 1 else float("nan")

def paired_two_way_cluster_bootstrap(
    by, bp, py, pp,
    github_ids, mastodon_ids,
    nboot, rng,
):
    """
    Paired two-way pigeonhole bootstrap.

    Independently resamples GitHub and Mastodon account clusters.
    Each pair receives the product of its two endpoint multiplicities.
    The same pair weights are applied to baseline and protected predictions.
    """

    arrays = [by, bp, py, pp, github_ids, mastodon_ids]

    if len({len(x) for x in arrays}) != 1:
        return {"status": "length_mismatch"}

    if not np.array_equal(by, py):
        return {"status": "unmatched_test_labels"}

    if pd.isna(github_ids).any() or pd.isna(mastodon_ids).any():
        return {"status": "missing_account_ids"}

    if len(np.unique(github_ids)) < 2 or len(np.unique(mastodon_ids)) < 2:
        return {"status": "insufficient_account_clusters"}

    g_codes, g_values = pd.factorize(github_ids, sort=True)
    m_codes, m_values = pd.factorize(mastodon_ids, sort=True)

    n_g = len(g_values)
    n_m = len(m_values)

    vals = []
    skipped = 0

    for _ in range(nboot):
        g_draw = rng.integers(0, n_g, size=n_g)
        m_draw = rng.integers(0, n_m, size=n_m)

        g_mult = np.bincount(g_draw, minlength=n_g)
        m_mult = np.bincount(m_draw, minlength=n_m)

        weights = g_mult[g_codes] * m_mult[m_codes]

        active = weights > 0

        if not active.any() or len(np.unique(by[active])) < 2:
            skipped += 1
            continue

        sample_weights = weights[active]

        b = f1_score(
            by[active], bp[active],
            average="macro",
            zero_division=0,
            sample_weight=sample_weights,
        )

        p = f1_score(
            py[active], pp[active],
            average="macro",
            zero_division=0,
            sample_weight=sample_weights,
        )

        class_weights = np.bincount(
            by[active],
            weights=sample_weights,
            minlength=2,
        )

        majority = int(np.argmax(class_weights))

        prior = f1_score(
            by[active],
            np.full(active.sum(), majority),
            average="macro",
            zero_division=0,
            sample_weight=sample_weights,
        )

        if prior < 1:
            baseline_leakage = (b - prior) / (1 - prior)
            protected_leakage = (p - prior) / (1 - prior)
            vals.append(protected_leakage - baseline_leakage)
        else:
            skipped += 1

    if not vals:
        return {"status": "no_valid_replicates"}

    return {
        "status": "ok",
        "bootstrap_type": "two_way_pigeonhole_account_cluster",
        "github_clusters": int(n_g),
        "mastodon_clusters": int(n_m),
        "delta_leakage_ci95": [
            float(np.quantile(vals, 0.025)),
            float(np.quantile(vals, 0.975)),
        ],
        "bootstrap_replicates": len(vals),
        "skipped_replicates": skipped,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",type=Path,default=Path("."))
    ap.add_argument("--bootstrap",type=int,default=2000)
    args=ap.parse_args()
    project=args.project_root.resolve()
    out=project/"results/evaluation/phase8/metadata_fa_ldp_adaptive"
    out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261226)
    manifest_path = (
        project.parent
        / "RealWorldData/account_metadata/evidence/"
        / "metadata_pair_dataset_v2_manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    required_manifest_columns = {
        "pair_id",
        "github_user_id",
        "mastodon_account_id",
        "split",
        "label",
    }

    if not required_manifest_columns.issubset(manifest.columns):
        raise ValueError("Metadata evidence manifest is missing required columns.")

    if manifest["pair_id"].duplicated().any():
        raise ValueError("Duplicate pair IDs in metadata evidence manifest.")

    manifest["pair_id"] = manifest["pair_id"].astype(str)
    manifest = manifest.set_index("pair_id")
    cache={}
    rows=[]
    for seed in SEEDS:
        for arm in ["original_baseline"]+[f"fa_ldp_eps_{e}" for e in EPS]:
            model_scores={}
            data_path=None
            for name in MODELS:
                mp,dp=paths(project,seed,arm,name)
                data_path=dp
                if not mp.exists(): raise FileNotFoundError(mp)
            df,features=load_data(data_path)
            df=df.sort_values("pair_id",kind="stable").reset_index(drop=True)
            if arm == "original_baseline":
                baseline_df, baseline_features = df.copy(), list(features)
            else:
                if features != baseline_features:
                    raise ValueError(f"Feature schema/order mismatch for {data_path}")
                key_cols = [c for c in ("pair_id", "split", "label", "identity_a", "identity_b",
                                        "profile_a", "profile_b", "platform_pair")
                            if c in baseline_df.columns and c in df.columns]
                if "pair_id" not in key_cols:
                    raise ValueError("Metadata paired evaluation requires pair_id.")
                left = baseline_df.sort_values("pair_id", kind="stable").reset_index(drop=True)
                right = df.sort_values("pair_id", kind="stable").reset_index(drop=True)
                if len(left) != len(right) or not left[key_cols].equals(right[key_cols]):
                    raise ValueError(f"Identity/split/label alignment failed for {data_path}")
            val=df[df.split=="validation"].reset_index(drop=True)
            test=df[df.split=="test"].reset_index(drop=True)
            test_pair_ids = test["pair_id"].astype(str).to_numpy()

            cluster_rows = manifest.reindex(test_pair_ids)

            if cluster_rows[
                ["github_user_id", "mastodon_account_id", "split", "label"]
            ].isna().any().any():
                raise ValueError(
                    f"Missing identity evidence for test pairs in {data_path}"
                )

            if not (cluster_rows["split"].astype(str) == "test").all():
                raise ValueError("Manifest/test split mismatch.")

            if not np.array_equal(
                cluster_rows["label"].astype(int).to_numpy(),
                test["label"].astype(int).to_numpy(),
            ):
                raise ValueError("Manifest/test label mismatch.")

            github_ids = cluster_rows["github_user_id"].astype(str).to_numpy()
            mastodon_ids = cluster_rows["mastodon_account_id"].astype(str).to_numpy()

            for name in MODELS:
                mp,_=paths(project,seed,arm,name)
                model=load_model(mp,name)
                model_scores[name]=(metrics(model,val,features),metrics(model,test,features))
            # Validation-only attacker selection; MODELS order breaks exact ties.
            selected=max(MODELS,key=lambda n:model_scores[n][0]["macro_f1"])
            v,t=model_scores[selected]
            prior,leak=leakage(t["macro_f1"],t["y"])
            cache[(seed,arm)] = (
                t["y"],
                t["pred"],
                leak,
                test_pair_ids,
                github_ids,
                mastodon_ids,
            )
            rows.append({"seed":seed,"arm":arm,
                "epsilon":None if arm=="original_baseline" else arm.rsplit("_",1)[1],
                "selected_attacker":selected,"validation_macro_f1":v["macro_f1"],
                "test_macro_f1":t["macro_f1"],"test_binary_f1":t["binary_f1"],
                "test_accuracy":t["accuracy"],"test_precision":t["precision"],
                "test_recall":t["recall"],"test_prior_macro_f1":prior,
                "test_normalized_leakage":leak,"n_validation":v["n"],"n_test":t["n"]})
            print(f"seed {seed} {arm}: {selected}, val macro-F1={v['macro_f1']:.4f}, "
                  f"test macro-F1={t['macro_f1']:.4f}, leakage={leak:.4f}")
    detail=pd.DataFrame(rows)
    detail.to_csv(out/"metadata_adaptive_per_seed.csv",index=False)
    paired=[]
    for seed in SEEDS:
        by, bp, bl, base_pairs, github_ids, mastodon_ids = cache[
            (seed, "original_baseline")
        ]

        for eps in EPS:
            arm = f"fa_ldp_eps_{eps}"

            py, pp, pl, protected_pairs, protected_github, protected_mastodon = (
                cache[(seed, arm)]
            )

            if not np.array_equal(base_pairs, protected_pairs):
                raise ValueError(f"Pair ID mismatch for {seed}, {eps}")

            if not np.array_equal(github_ids, protected_github):
                raise ValueError(f"GitHub identity mismatch for {seed}, {eps}")

            if not np.array_equal(mastodon_ids, protected_mastodon):
                raise ValueError(f"Mastodon identity mismatch for {seed}, {eps}")

            boot = paired_two_way_cluster_bootstrap(
                by, bp, py, pp,
                github_ids, mastodon_ids,
                args.bootstrap, rng,
            )
            paired.append({"seed":seed,"epsilon":eps,"baseline_leakage":bl,
                "protected_leakage":pl,"delta_protected_minus_baseline":pl-bl,
                "paired_bootstrap":json.dumps(boot)})
    pd.DataFrame(paired).to_csv(out/"metadata_adaptive_paired_deltas.csv",index=False)
    summaries=[]
    pdf=pd.DataFrame(paired)
    for eps in EPS:
        g=pdf[pdf.epsilon==eps]
        d=g.delta_protected_minus_baseline.astype(float)
        b=g.baseline_leakage.astype(float); q=g.protected_leakage.astype(float)
        summaries.append({"epsilon":eps,"n_seeds":len(g),
            "baseline_leakage_mean":float(b.mean()),"baseline_leakage_sd":float(b.std(ddof=1)),
            "protected_leakage_mean":float(q.mean()),"protected_leakage_sd":float(q.std(ddof=1)),
            "delta_mean":float(d.mean()),"delta_sd":float(d.std(ddof=1)),
            "seeds_with_privacy_improvement":int((d<0).sum())})
    pd.DataFrame(summaries).to_csv(out/"metadata_adaptive_summary.csv",index=False)
    report={"status":"COMPLETED","selection":"best validation macro-F1 independently for every seed and arm",
        "test":"one evaluation of validation-selected saved model; estimator default predict threshold",
        "normalized_leakage":"(test macro-F1 - majority-only test macro-F1)/(1 - majority-only test macro-F1)",
        "protector_rerun":False,"attacker_training":False,"seeds":SEEDS,"epsilons":EPS,
        "attackers":MODELS,"summary_by_epsilon":summaries,
        "caveat":"Five perturbation seeds share the same underlying dataset and split. Do not pool 5x test rows as independent. Confirm exact Phase 4 task compatibility before inserting these values into ILI."}
    (out/"metadata_adaptive_report.json").write_text(json.dumps(report,indent=2))
    print("\nSummary:")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"\nOutputs: {out}")

if __name__=="__main__": main()
