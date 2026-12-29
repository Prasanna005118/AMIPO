#!/usr/bin/env python3
"""
AMIPO LINKSOCIAL: 1..6-hop back-translation experiment + evaluation.

Run from Version-2a:
    python scripts/run_pbt_steps.py

What each method does:
    1: English -> German -> English
    2: English -> German -> French -> English
    3: English -> German -> French -> Spanish -> English
    4: English -> German -> French -> Spanish -> Russian -> English
    5: English -> German -> French -> Spanish -> Russian -> Japanese -> English
    6: English -> German -> French -> Spanish -> Russian -> Japanese -> Chinese -> English

Only `bio` is translated. Usernames, full names, locations, URLs, picture URLs,
and LINKSOCIAL bigrams are preserved. This avoids translating handles, names,
places, and URL evidence. Empty/non-English bios are passed through as-is.

The NLLB model is downloaded once and reused for every hop:
    facebook/nllb-200-distilled-600M

This is an AMIPO experiment inspired by pivot-based translation, not a claim
of exact reproduction of a particular PbT paper.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/cross_platform/linksocial"
OUT_DIR = ROOT / "results/protectors/pbt_steps"
PROFILES_PATH = DATA_DIR / "profiles.parquet"
PAIRS_PATH = DATA_DIR / "identity_pairs.parquet"

SEED = 42
MODEL_ID = "facebook/nllb-200-distilled-600M"
# Six distinct pivot languages, chained in this order.
PIVOTS = [
    ("German", "deu_Latn"),
    ("French", "fra_Latn"),
    ("Spanish", "spa_Latn"),
    ("Russian", "rus_Cyrl"),
    ("Japanese", "jpn_Jpan"),
    ("Chinese", "zho_Hans"),
]
LANG_EN = "eng_Latn"
META_COLUMNS = {
    "pair_id", "split", "platform_pair", "identity_a", "identity_b",
    "profile_a", "profile_b", "label", "negative_type",
}


def text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def select_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], denom,
        out=np.zeros_like(denom), where=denom > 0,
    )
    return float(thresholds[int(np.nanargmax(f1))])


def binary_metrics(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def ranking_metrics(meta, scores):
    frame = meta[["platform_pair", "identity_a", "identity_b", "label"]].copy()
    frame["score"] = scores
    # A query is one left-side identity within a platform pair. Candidate
    # right-side identities are ranked by the attacker score.
    p1, aps = [], []
    for _, group in frame.groupby(["platform_pair", "identity_a"], sort=False):
        group = group.sort_values("score", ascending=False)
        labels = group["label"].to_numpy(dtype=int)
        if not np.any(labels == 1):
            continue
        p1.append(float(labels[0]))
        positive_ranks = np.flatnonzero(labels == 1) + 1
        aps.append(float(np.mean([(i + 1) / rank for i, rank in enumerate(positive_ranks)])))
    return {
        "p_at_1": float(np.mean(p1)) if p1 else None,
        "map": float(np.mean(aps)) if aps else None,
        "queries": len(p1),
    }


class NLLBTranslator:
    def __init__(self, device="cpu", batch_size=8, max_input_tokens=256,
                 max_output_tokens=256):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError as exc:
            raise RuntimeError(
                "Missing translation dependencies. Install with:\n"
                "  pip install -U 'transformers>=4.40,<5' sentencepiece sacremoses"
            ) from exc
        self.torch = torch
        self.device = device
        self.batch_size = int(batch_size)
        self.max_input_tokens = int(max_input_tokens)
        self.max_output_tokens = int(max_output_tokens)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_ID, torch_dtype=dtype
        ).to(device)
        self.model.eval()

    def translate_batch(self, texts, source_lang, target_lang):
        if not texts:
            return []
        self.tokenizer.src_lang = source_lang
        bos_id = self.tokenizer.convert_tokens_to_ids(target_lang)
        outputs = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            encoded = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True,
                max_length=self.max_input_tokens,
            ).to(self.device)
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **encoded,
                    forced_bos_token_id=bos_id,
                    max_new_tokens=self.max_output_tokens,
                    num_beams=2,
                )
            outputs.extend(self.tokenizer.batch_decode(
                generated, skip_special_tokens=True
            ))
        return outputs

    def translate_series(self, values, source_lang, target_lang):
        """Translate unique non-empty strings once, then map back to rows."""
        values = [text(v) for v in values]
        unique = list(dict.fromkeys(v for v in values if v.strip()))
        mapping = {}
        for start in range(0, len(unique), self.batch_size):
            chunk = unique[start:start + self.batch_size]
            mapping.update(zip(
                chunk, self.translate_batch(chunk, source_lang, target_lang)
            ))
        return [mapping.get(v, v) if v.strip() else v for v in values]


def apply_chain(profiles, translator, hops, batch_size):
    out = profiles.copy()
    bios = out["bio"].map(text).tolist()
    current_lang = LANG_EN
    for pivot_name, pivot_code in PIVOTS[:hops]:
        print(f"      English-chain hop: {current_lang} -> {pivot_name}")
        bios = translator.translate_series(bios, current_lang, pivot_code)
        current_lang = pivot_code
    print(f"      Return hop: {current_lang} -> English")
    bios = translator.translate_series(bios, current_lang, LANG_EN)
    out["bio"] = bios
    return out


def build_features(profiles, pairs):
    # Import the project's canonical 38-feature implementation. Do not
    # duplicate or subtly diverge from LINKSOCIAL's feature definitions.
    sys.path.insert(0, str(ROOT))
    from scripts.prepare_linksocial import pair_features

    lookup = {
        row["profile_file"]: row
        for row in profiles.to_dict(orient="records")
    }
    rows = []
    for pair in pairs.itertuples(index=False):
        a = lookup[pair.profile_a]
        b = lookup[pair.profile_b]
        rows.append(pair_features(a, b))
    feature_frame = pd.DataFrame(rows).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)
    return feature_frame


def evaluate_variant(name, profiles, pairs, iterations, depth, learning_rate,
                     thread_count):
    from catboost import CatBoostClassifier

    features = build_features(profiles, pairs)
    feature_cols = list(features.columns)
    data = pd.concat([pairs.reset_index(drop=True), features], axis=1)
    train = data[data.split == "train"]
    valid = data[data.split == "validation"]
    test = data[data.split == "test"]
    X_train, y_train = train[feature_cols], train.label.to_numpy(dtype=int)
    X_valid, y_valid = valid[feature_cols], valid.label.to_numpy(dtype=int)
    X_test, y_test = test[feature_cols], test.label.to_numpy(dtype=int)

    model = CatBoostClassifier(
        iterations=iterations, depth=depth, learning_rate=learning_rate,
        loss_function="Logloss", eval_metric="AUC",
        auto_class_weights="Balanced", random_seed=SEED,
        allow_writing_files=False, verbose=False, thread_count=thread_count,
    )
    model.fit(
        X_train, y_train, eval_set=(X_valid, y_valid),
        early_stopping_rounds=100, use_best_model=True, verbose=False,
    )
    valid_scores = model.predict_proba(X_valid)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    threshold = select_threshold(y_valid, valid_scores)
    result = {
        "variant": name,
        "best_iteration": int(model.get_best_iteration()),
        "threshold": threshold,
        "validation": binary_metrics(y_valid, valid_scores, threshold),
        "test": binary_metrics(y_test, test_scores, threshold),
        "test_ranking": ranking_metrics(test, test_scores),
    }
    model_dir = OUT_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_dir / f"{name}.cbm"))
    pred = test[["pair_id", "platform_pair", "identity_a", "identity_b",
                 "label", "profile_a", "profile_b"]].copy()
    pred["score"] = test_scores
    pred["prediction"] = (test_scores >= threshold).astype(int)
    pred.to_parquet(OUT_DIR / "predictions" / f"{name}_test.parquet", index=False)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=256)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--thread-count", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not PROFILES_PATH.exists() or not PAIRS_PATH.exists():
        raise FileNotFoundError(
            f"Missing LINKSOCIAL prepared data. Expected {PROFILES_PATH} and {PAIRS_PATH}"
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "variants").mkdir(exist_ok=True)
    (OUT_DIR / "predictions").mkdir(exist_ok=True)
    profiles = pd.read_parquet(PROFILES_PATH)
    pairs = pd.read_parquet(PAIRS_PATH)
    if "bio" not in profiles or "profile_file" not in profiles:
        raise ValueError("profiles.parquet is missing bio/profile_file columns")
    if pairs["profile_a"].isna().any() or pairs["profile_b"].isna().any():
        raise ValueError("Pair table contains missing profile references")

    print(f"Profiles: {len(profiles):,} | pairs: {len(pairs):,}")
    print("Loading NLLB model:", MODEL_ID)
    translator = NLLBTranslator(
        device=args.device, batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens,
    )

    results = []
    # Baseline evaluated through the same feature builder and CatBoost setup.
    print("\n[BASELINE] Original profiles")
    results.append(evaluate_variant(
        "baseline_original", profiles, pairs, args.iterations, args.depth,
        args.learning_rate, args.thread_count,
    ))

    for hops in range(1, 7):
        name = f"pbt_{hops}_pivot"
        variant_path = OUT_DIR / "variants" / f"profiles_{name}.parquet"
        if variant_path.exists() and not args.force:
            print(f"\n[{name}] Reusing cached transformed profiles: {variant_path}")
            transformed = pd.read_parquet(variant_path)
        else:
            print(f"\n[{name}] {hops} pivot language(s) + return to English")
            transformed = apply_chain(profiles, translator, hops, args.batch_size)
            # Guard fields that must remain unchanged.
            for col in ("username", "full_name", "location", "external_url",
                        "picture_url", "bigrams"):
                if col in profiles and not profiles[col].equals(transformed[col]):
                    raise AssertionError(f"Protected field unexpectedly changed: {col}")
            transformed.to_parquet(variant_path, index=False)

        changed = (profiles["bio"].fillna("").astype(str) !=
                   transformed["bio"].fillna("").astype(str))
        changed_count = int(changed.sum())
        print(f"      Changed bios: {changed_count:,}/{len(profiles):,}")
        results.append(evaluate_variant(
            name, transformed, pairs, args.iterations, args.depth,
            args.learning_rate, args.thread_count,
        ))

    summary = {
        "experiment": "AMIPO LINKSOCIAL back-translation pivot-depth comparison",
        "model": MODEL_ID,
        "pivot_order": [{"name": n, "code": c} for n, c in PIVOTS],
        "methods": {
            f"pbt_{i}_pivot": ["English"] +
                [n for n, _ in PIVOTS[:i]] + ["English"]
            for i in range(1, 7)
        },
        "translated_field": "bio only",
        "preserved_fields": [
            "username", "full_name", "location", "external_url",
            "picture_url", "bigrams",
        ],
        "evaluation": "CatBoost trained separately per variant; threshold selected on validation split; test reported once",
        "results": results,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    rows = []
    for item in results:
        rows.append({
            "variant": item["variant"],
            "validation_f1": item["validation"]["f1"],
            "test_f1": item["test"]["f1"],
            "test_roc_auc": item["test"]["roc_auc"],
            "test_pr_auc": item["test"]["pr_auc"],
            "test_p_at_1": item["test_ranking"]["p_at_1"],
            "test_map": item["test_ranking"]["map"],
            "threshold": item["threshold"],
            "best_iteration": item["best_iteration"],
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT_DIR / "comparison.csv", index=False)
    print("\n================ COMPARISON ================")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved: {OUT_DIR / 'comparison.csv'}")
    print(f"Saved: {OUT_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
