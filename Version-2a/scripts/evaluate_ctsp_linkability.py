#!/usr/bin/env python3
"""Evaluate the LINKSOCIAL bio-only pairwise attacker against CTSP-protected bios.

Feature space:
  * character TF-IDF cosine similarity (2-5 character n-grams)
  * word TF-IDF cosine similarity (1-2 word n-grams)
  * pairwise differences and means of handcrafted stylometric features

The vectorizers are fitted only on training-split bios. The same identity pairs,
labels and splits are used for original, frozen and adaptive protocols.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score,
)

try:
    from catboost import CatBoostClassifier
except ImportError as exc:
    raise SystemExit(
        "CatBoost is required. Install it in the AMIPO environment with: "
        "pip install catboost"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cross_platform/linksocial"
ORIGINAL_PATH = DATA / "profiles.parquet"
PROTECTED_PATH = ROOT / "results/protectors/research/stylometric_backtranslation_final/linksocial_profiles_ctsp_protected.parquet"
PAIRS_PATH = DATA / "identity_pairs.parquet"
OUTPUT_PATH = ROOT / "results/evaluation/ctsp_linkability_v2"

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENTENCE_RE = re.compile(r"[.!?]+")
FUNCTION_WORDS = (
    "a an the and or but if because as of at by for from in into on onto to with "
    "without about after before between through during i me my mine we us our you "
    "your he she they them their it this that these those is am are was were be "
    "been being have has had do does did not no so very just also than then there "
    "here who what when".split()
)


def clean_bio(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


def stylometric_features(value):
    text = clean_bio(value).strip()
    lower = text.lower()
    words = WORD_RE.findall(lower)
    n = len(words)
    chars = max(len(text), 1)
    lengths = np.asarray([len(w) for w in words], dtype=float)
    sentences = [s for s in SENTENCE_RE.split(text) if s.strip()]
    sent_lengths = np.asarray([len(WORD_RE.findall(s)) for s in sentences], dtype=float)

    def ratio(a, b):
        return float(a / b) if b else 0.0

    alpha = sum(c.isalpha() for c in text)
    punctuation = sum(not c.isalnum() and not c.isspace() for c in text)
    values = [
        np.log1p(n),
        float(lengths.mean()) if n else 0.0,
        float(lengths.std()) if n else 0.0,
        ratio(len(set(words)), n),
        float(sent_lengths.mean()) if len(sent_lengths) else 0.0,
        float(sent_lengths.std()) if len(sent_lengths) else 0.0,
        np.log1p(len(sentences)),
        ratio(punctuation, chars),
        ratio(text.count(","), chars),
        ratio(text.count("."), chars),
        ratio(text.count("!"), chars),
        ratio(text.count("?"), chars),
        ratio(text.count(";"), chars),
        ratio(text.count(":"), chars),
        ratio(sum(c.isupper() for c in text), alpha),
        ratio(sum(c.isdigit() for c in text), chars),
        ratio(len(re.findall(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", lower)), n),
        ratio(sum(words.count(w) for w in ("i", "me", "my", "we", "us", "our")), n),
        ratio(sum(words.count(w) for w in ("you", "your")), n),
        ratio(sum(words.count(w) for w in ("he", "she", "they", "them", "their")), n),
        ratio(len(re.findall(r"[!?.,;:]{2,}", text)), chars),
        ratio(sum(1 for _ in re.findall(r"\b[A-Z]{2,}\b", text)), max(n, 1)),
    ]
    values.extend(ratio(words.count(w), n) for w in FUNCTION_WORDS)
    return np.asarray(values, dtype=np.float32)


def make_feature_space(profiles, fit=True, vectorizers=None):
    texts = profiles["bio"].map(clean_bio).tolist()
    if fit:
        char_vec = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=2,
            max_features=180_000, sublinear_tf=True, dtype=np.float32,
        )
        word_vec = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2,
            max_features=100_000, sublinear_tf=True,
            strip_accents="unicode", dtype=np.float32,
        )
        # Fit only on training profiles, not validation or test profiles.
        train_texts = profiles.loc[profiles["split"] == "train", "bio"].map(clean_bio).tolist()
        if not any(t.strip() for t in train_texts):
            raise ValueError("No non-empty training bios.")
        char_vec.fit(train_texts)
        word_vec.fit(train_texts)
    else:
        char_vec, word_vec = vectorizers

    char_matrix = char_vec.transform(texts).tocsr()
    word_matrix = word_vec.transform(texts).tocsr()
    style_matrix = np.vstack([stylometric_features(t) for t in texts])
    keys = profiles["profile_file"].astype(str).tolist()
    if len(keys) != len(set(keys)):
        raise ValueError("profile_file must be unique.")
    index = {key: i for i, key in enumerate(keys)}
    return (char_matrix, word_matrix, style_matrix, index), (char_vec, word_vec)


def pair_features(pairs, feature_space):
    char_m, word_m, style_m, index = feature_space
    a_keys = pairs["profile_a"].astype(str).tolist()
    b_keys = pairs["profile_b"].astype(str).tolist()
    missing = (set(a_keys) | set(b_keys)) - set(index)
    if missing:
        raise ValueError(f"{len(missing)} profile_file references missing; examples: {list(missing)[:3]}")
    ai = np.fromiter((index[k] for k in a_keys), dtype=np.int64, count=len(a_keys))
    bi = np.fromiter((index[k] for k in b_keys), dtype=np.int64, count=len(b_keys))

    char_sim = np.asarray(char_m[ai].multiply(char_m[bi]).sum(axis=1)).ravel()
    word_sim = np.asarray(word_m[ai].multiply(word_m[bi]).sum(axis=1)).ravel()
    sa, sb = style_m[ai], style_m[bi]
    style_diff = np.abs(sa - sb)
    style_mean = (sa + sb) / 2.0
    x = np.column_stack([char_sim, word_sim, style_diff, style_mean]).astype(np.float32)
    return x


def fit_attacker(x, y, seed=42):
    model = CatBoostClassifier(
        iterations=800,
        depth=7,
        learning_rate=0.04,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x, y)
    return model


def choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    idx = int(np.nanargmax(f1))
    return float(thresholds[idx]), float(f1[idx])


def score_metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(np.int8)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc_average_precision": float(average_precision_score(y, scores)),
        "positive_prediction_rate": float(pred.mean()),
        "positive_label_rate": float(y.mean()),
    }


def evaluate_protocol(name, model, threshold, pairs_test, x_test):
    y = pairs_test["label"].astype(int).to_numpy()
    scores = model.predict_proba(x_test)[:, 1]
    result = {"test": score_metrics(y, scores, threshold), "predictions": scores}
    per_pair = {}
    for platform_pair, idx in pairs_test.groupby("platform_pair").groups.items():
        loc = np.asarray(list(idx), dtype=np.int64)
        # group indices are original dataframe indices; reset before calling.
        sub_y = y[loc]
        sub_s = scores[loc]
        per_pair[str(platform_pair)] = score_metrics(sub_y, sub_s, threshold)
    result["per_platform_pair"] = per_pair
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=ORIGINAL_PATH)
    parser.add_argument("--protected", type=Path, default=PROTECTED_PATH)
    parser.add_argument("--pairs", type=Path, default=PAIRS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for path in (args.original, args.protected, args.pairs):
        if not path.exists():
            raise FileNotFoundError(path)

    original = pd.read_parquet(args.original)
    protected = pd.read_parquet(args.protected)
    pairs = pd.read_parquet(args.pairs).copy().reset_index(drop=True)

    for frame in (original, protected):
        frame["profile_file"] = frame["profile_file"].astype(str)
        frame["split"] = frame["split"].astype(str)
    pairs["split"] = pairs["split"].astype(str)
    pairs["profile_a"] = pairs["profile_a"].astype(str)
    pairs["profile_b"] = pairs["profile_b"].astype(str)

    # Verify profile identity and split assignments did not change.
    identity_cols = ["profile_file", "identity_id", "platform", "split"]
    left = original[identity_cols].sort_values("profile_file").reset_index(drop=True)
    right = protected[identity_cols].sort_values("profile_file").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("Original/protected profile identity or split mapping changed.")

    if set(original.columns) != set(protected.columns):
        raise ValueError("Original/protected column sets differ.")
    compare_cols = sorted(c for c in original.columns if c != "bio")
    original_check = original.sort_values("profile_file").reset_index(drop=True)
    protected_check = protected.sort_values("profile_file").reset_index(drop=True)
    if not original_check[compare_cols].equals(protected_check[compare_cols]):
        raise ValueError("A non-bio column changed in the protected dataset.")
    if any(
        clean_bio(original_bio).strip() == "" and clean_bio(protected_bio).strip() != ""
        for original_bio, protected_bio in zip(original["bio"], protected["bio"])
    ):
        raise ValueError("An originally empty bio became non-empty.")
 
    original_split = original.set_index("profile_file")["split"].to_dict()
    for col in ("profile_a", "profile_b"):
        mapped = pairs[col].map(original_split)
        if mapped.isna().any() or not mapped.astype(str).equals(pairs["split"]):
            raise ValueError(f"Pair split does not agree with profile split for {col}.")

    train_pairs = pairs[pairs.split == "train"].reset_index(drop=True)
    val_pairs = pairs[pairs.split == "validation"].reset_index(drop=True)
    test_pairs = pairs[pairs.split == "test"].reset_index(drop=True)
    y_train = train_pairs["label"].astype(int).to_numpy()
    y_val = val_pairs["label"].astype(int).to_numpy()

    # ORIGINAL baseline: vectorizers and model fitted on original train only.
    original_space, original_vecs = make_feature_space(original, fit=True)
    x_train = pair_features(train_pairs, original_space)
    x_val = pair_features(val_pairs, original_space)
    x_test = pair_features(test_pairs, original_space)
    original_model = fit_attacker(x_train, y_train, args.seed)
    original_val_scores = original_model.predict_proba(x_val)[:, 1]
    original_threshold, original_val_f1 = choose_threshold(y_val, original_val_scores)
    original_eval = evaluate_protocol("original", original_model, original_threshold, test_pairs, x_test)
    original_eval["validation_best_f1"] = original_val_f1
    original_eval["validation"] = score_metrics(y_val, original_val_scores, original_threshold)

    # FROZEN attacker: original vectorizers/model/threshold, protected test bios.
    # Reuse original fitted vectorizers; transform protected profiles without refitting.
    protected_frozen_space, _ = make_feature_space(
        protected, fit=False, vectorizers=original_vecs
    )
    x_protected_test_frozen = pair_features(test_pairs, protected_frozen_space)
    frozen_eval = evaluate_protocol(
        "frozen", original_model, original_threshold, test_pairs, x_protected_test_frozen
    )

    # ADAPTIVE attacker: fit vectorizers and model on protected train only.
    protected_space, _ = make_feature_space(protected, fit=True)
    xp_train = pair_features(train_pairs, protected_space)
    xp_val = pair_features(val_pairs, protected_space)
    xp_test = pair_features(test_pairs, protected_space)
    adaptive_model = fit_attacker(xp_train, y_train, args.seed)
    adaptive_val_scores = adaptive_model.predict_proba(xp_val)[:, 1]
    adaptive_threshold, adaptive_val_f1 = choose_threshold(y_val, adaptive_val_scores)
    adaptive_eval = evaluate_protocol(
        "adaptive", adaptive_model, adaptive_threshold, test_pairs, xp_test
    )
    adaptive_eval["validation_best_f1"] = adaptive_val_f1
    adaptive_eval["validation"] = score_metrics(y_val, adaptive_val_scores, adaptive_threshold)

    # Char-only and word-only similarity diagnostics on the original test set.
    char_only = x_test[:, 0]
    word_only = x_test[:, 1]
    char_threshold, _ = choose_threshold(y_val, original_val_scores)  # report model threshold separately
    char_val = pair_features(val_pairs, original_space)[:, 0]
    word_val = pair_features(val_pairs, original_space)[:, 1]
    char_t, _ = choose_threshold(y_val, char_val)
    word_t, _ = choose_threshold(y_val, word_val)

    original_bios = original["bio"].map(clean_bio)
    protected_bios = protected["bio"].map(clean_bio)
    changed_mask = original_bios.ne(protected_bios)
    coverage_by_split = {}
    for split_name, group in original.groupby("split"):
        idx = group.index
        nonempty = original.loc[idx, "bio"].map(clean_bio).str.strip().ne("")
        changed = changed_mask.loc[idx]
        coverage_by_split[str(split_name)] = {
            "profiles": int(len(group)),
            "nonempty_bios": int(nonempty.sum()),
            "changed_bios": int(changed.sum()),
            "changed_share_all_profiles": float(changed.mean()) if len(group) else 0.0,
            "changed_share_nonempty_bios": float(changed.sum() / nonempty.sum()) if nonempty.sum() else 0.0,
        }

    coverage_by_platform = {}
    for platform_name, group in original.groupby("platform"):
        idx = group.index
        nonempty = original.loc[idx, "bio"].map(clean_bio).str.strip().ne("")
        changed = changed_mask.loc[idx]
        coverage_by_platform[str(platform_name)] = {
            "profiles": int(len(group)),
            "nonempty_bios": int(nonempty.sum()),
            "changed_bios": int(changed.sum()),
            "changed_share_nonempty_bios": float(changed.sum() / nonempty.sum()) if nonempty.sum() else 0.0,
        }

    results = {
        "status": "success",
        "experiment": "LINKSOCIAL bio-only pairwise text attacker v2 evaluated against CTSP",
        "model": "CatBoost on character TF-IDF cosine, word TF-IDF cosine, and pairwise stylometric features",
        "vectorizers": {
            "character": "char n-grams 2-5, max_features=180000",
            "word": "word n-grams 1-2, max_features=100000",
            "fit_scope": "training-split bios only",
        },
        "profile_count": int(len(original)),
        "pair_count": int(len(pairs)),
        "split_pair_counts": {str(k): int(v) for k, v in pairs["split"].value_counts().items()},
        "changed_bios": int(changed_mask.sum()),
        "protection_coverage": {
            "changed_share_all_profiles": float(changed_mask.mean()),
            "changed_share_nonempty_bios": float(changed_mask.sum() / original_bios.str.strip().ne("").sum()),
            "by_split": coverage_by_split,
            "by_platform": coverage_by_platform,
        },
        "integrity_checks": {
            "profile_identity_and_split_mapping_unchanged": True,
            "all_non_bio_columns_unchanged": True,
            "originally_empty_bios_remain_empty": True,
        },
        "original_baseline": {
            "validation": original_eval["validation"],
            "test": original_eval["test"],
            "per_platform_pair": original_eval["per_platform_pair"],
        },
        "frozen_attacker_on_protected": {
            "threshold_source": "original validation",
            "test": frozen_eval["test"],
            "per_platform_pair": frozen_eval["per_platform_pair"],
        },
        "adaptive_attacker_on_protected": {
            "validation": adaptive_eval["validation"],
            "test": adaptive_eval["test"],
            "per_platform_pair": adaptive_eval["per_platform_pair"],
        },
        "text_similarity_diagnostics": {
            "character_cosine_test": score_metrics(
                test_pairs["label"].astype(int).to_numpy(), char_only, char_t
            ),
            "word_cosine_test": score_metrics(
                test_pairs["label"].astype(int).to_numpy(), word_only, word_t
            ),
        },
        "limitations": [
            "LINKSOCIAL contains short profile bios; this is not long-document authorship attribution.",
            "Character n-grams capture lexical overlap as well as writing style.",
            "No usernames, names, URLs, location, pictures, or non-bio metadata enter the attacker.",
            "The test split is used only for final reporting, not model or threshold selection.",
        ],
    }

    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "ctsp_linkability_v2_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))

    pred_rows = []
    for protocol, scores, threshold in (
        ("original_baseline", original_eval["predictions"], original_threshold),
        ("frozen_attacker_on_protected", frozen_eval["predictions"], original_threshold),
        ("adaptive_attacker_on_protected", adaptive_eval["predictions"], adaptive_threshold),
    ):
        frame = test_pairs[["pair_id", "platform_pair", "label"]].copy()
        frame["protocol"] = protocol
        frame["score"] = scores
        frame["threshold"] = threshold
        frame["prediction"] = (scores >= threshold).astype(np.int8)
        pred_rows.append(frame)
    pd.concat(pred_rows, ignore_index=True).to_csv(
        args.output / "ctsp_linkability_v2_test_predictions.csv", index=False
    )

    summary = {
        "status": "success",
        "metrics_file": str(metrics_path),
        "output": str(args.output),
        "original_baseline": results["original_baseline"]["test"],
        "frozen_attacker_on_protected": results["frozen_attacker_on_protected"]["test"],
        "adaptive_attacker_on_protected": results["adaptive_attacker_on_protected"]["test"],
        "text_similarity_diagnostics": results["text_similarity_diagnostics"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
