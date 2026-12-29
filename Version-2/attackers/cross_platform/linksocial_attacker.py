#!/usr/bin/env python3
"""Unified LINKSOCIAL model comparison: Logistic Regression, CatBoost, HMM."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from hmmlearn.hmm import GaussianHMM
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
    balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from attackers.common import ROOT

SEED = 42
DATA = ROOT / "data/cross_platform/linksocial/pair_features.parquet"
MODEL_DIR = ROOT / "results/models/linksocial"
RESULT_DIR = ROOT / "results/attackers/linksocial"
META = {"pair_id", "split", "platform_pair", "identity_a", "identity_b",
        "profile_a", "profile_b", "label", "negative_type"}
HMM_FIELDS = (
    ("username_ratio", "username_both_present"),
    ("full_name_ratio", "full_name_both_present"),
    ("bio_ratio", "bio_both_present"),
    ("external_url_domain_jaccard", "external_url_both_present"),
    ("bigrams_jaccard", "bigrams_both_present"),
    ("location_ratio", "location_both_present"),
)


def select_threshold(y, scores):
    candidates = np.unique(np.r_[0.0, 0.5, 1.0, scores])
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        value = f1_score(y, scores >= t, zero_division=0)
        if value > best_f1:
            best_t, best_f1 = float(t), float(value)
    return best_t


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc_average_precision": float(average_precision_score(y, scores)),
    }


def save_run(name, model, frame, score_val, score_test, threshold):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / f"{name}.joblib")
    report = {"model": name, "threshold_selected_on": "validation"}
    for split, scores in (("validation", score_val), ("test", score_test)):
        part = frame[frame.split == split].reset_index(drop=True)
        report[split] = metrics(part.label.to_numpy(int), scores, threshold)
        output = part[["pair_id", "platform_pair", "identity_a",
                       "identity_b", "label", "negative_type"]].copy()
        output["score"] = scores
        output["prediction"] = (scores >= threshold).astype(int)
        output.to_parquet(RESULT_DIR / f"{name}_{split}_predictions.parquet", index=False)
    (RESULT_DIR / f"{name}_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + name)
    for split in ("validation", "test"):
        print(split, " | ".join(f"{k}={v:.4f}" for k, v in report[split].items()))
    return report


def sequences(frame, reverse=False):
    result = []
    for row in frame.itertuples(index=False):
        seq = [[float(getattr(row, sim)), float(getattr(row, present))]
               for sim, present in HMM_FIELDS]
        if reverse:
            seq.reverse()
        result.append(np.asarray(seq, dtype=np.float64))
    return np.stack(result)


def fit_hmms(X, y):
    models = {}
    for label in (0, 1):
        seqs = X[y == label]
        if len(seqs) < 20:
            raise ValueError(f"Too few sequences for HMM class {label}")
        lengths = [len(s) for s in seqs]
        model = GaussianHMM(n_components=2, covariance_type="diag",
            n_iter=200, tol=1e-3, min_covar=1e-3,
            random_state=SEED + label, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(np.concatenate(seqs), lengths)
        models[label] = model
    return models


def hmm_scores(models, X):
    return np.asarray([(models[1].score(s) - models[0].score(s)) / len(s)
                       for s in X], dtype=float)


def run_hmm(frame, reverse):
    name = "linksocial_profile_hmm_" + ("reverse" if reverse else "forward")
    tr = frame[frame.split == "train"].reset_index(drop=True)
    va = frame[frame.split == "validation"].reset_index(drop=True)
    te = frame[frame.split == "test"].reset_index(drop=True)
    model = fit_hmms(sequences(tr, reverse), tr.label.to_numpy(int))
    sv, st = hmm_scores(model, sequences(va, reverse)), hmm_scores(model, sequences(te, reverse))
    threshold = select_threshold(va.label.to_numpy(int), sv)
    return save_run(name, model, frame, sv, st, threshold)


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"{DATA} missing; run python scripts/prepare_linksocial.py first")
    df = pd.read_parquet(DATA)
    required_hmm = {x for pair in HMM_FIELDS for x in pair}
    missing = (META | required_hmm) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    features = [c for c in df.select_dtypes(include=[np.number]).columns if c not in META]
    if {"label", "identity_a", "identity_b", "pair_id"} & set(features):
        raise AssertionError("Leakage-prone metadata found in feature matrix")
    tr, va, te = (df[df.split == s].reset_index(drop=True)
                  for s in ("train", "validation", "test"))
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError("Empty split detected")
    Xtr = tr[features].replace([np.inf, -np.inf], np.nan)
    Xva = va[features].replace([np.inf, -np.inf], np.nan)
    Xte = te[features].replace([np.inf, -np.inf], np.nan)
    ytr, yva = tr.label.to_numpy(int), va.label.to_numpy(int)

    print("LINKSOCIAL model comparison")
    print("Rows:", len(df), "| Features:", len(features))
    print("Split sizes:", {s: int((df.split == s).sum()) for s in ("train", "validation", "test")})
    print("Class counts (train):", pd.Series(ytr).value_counts().to_dict())

    results = {}

    lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=3000, class_weight="balanced",
                                           random_state=SEED)),
    ])
    lr.fit(Xtr, ytr)
    lr_val, lr_test = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
    results["logistic_regression"] = save_run(
        "linksocial_logistic_regression", lr, df, lr_val, lr_test,
        select_threshold(yva, lr_val))

    cat = CatBoostClassifier(iterations=1200, depth=6, learning_rate=.03,
        loss_function="Logloss", eval_metric="AUC", auto_class_weights="Balanced",
        random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=4)
    cat.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=100, verbose=False)
    cat_val, cat_test = cat.predict_proba(Xva)[:, 1], cat.predict_proba(Xte)[:, 1]
    results["catboost"] = save_run(
        "linksocial_catboost", cat, df, cat_val, cat_test,
        select_threshold(yva, cat_val))
    cat.save_model(str(MODEL_DIR / "linksocial_catboost.cbm"))
    pd.DataFrame({"feature": features, "importance": cat.get_feature_importance()}
        ).sort_values("importance", ascending=False).to_csv(
            RESULT_DIR / "catboost_feature_importance.csv", index=False)

    # Static profile fields are treated as an artificial fixed sequence.
    # Reverse order is an explicit order-sensitivity check; neither is temporal.
    results["hmm_forward"] = run_hmm(df, reverse=False)
    results["hmm_reverse"] = run_hmm(df, reverse=True)

    (RESULT_DIR / "comparison_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print("\nSummary:", RESULT_DIR / "comparison_summary.json")
    print("HMM is an experimental profile-evidence model, not a temporal model.")


if __name__ == "__main__":
    main()
