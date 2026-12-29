from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path: str) -> dict:
    return json.loads(resolve(path).read_text())


def numeric_original_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    excluded = {
        "unified_user_id", "source_user_id", "source_dataset", "platform",
        "split", "platform_count", "identity_id", "label", "target",
        "text_available", "temporal_available", "spatial_available",
        "mobility_available", "interaction_available", "metadata_available",
    }
    cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded]
    if not cols:
        raise ValueError("No numeric original multimodal features found")
    x = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return x, cols


def make_pairs(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Build a deterministic, shared positive/negative pair population per split.

    Positives are same-identity records on different platforms. Negatives are
    different identities matched on the same ordered platform pair. Pair rows
    are generated once and reused for original and protected representations.
    """
    required = {"unified_user_id", "platform", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing pair keys: {sorted(required - set(df.columns))}")
    if df.duplicated(["unified_user_id", "platform"]).any():
        raise ValueError("Expected one row per (unified_user_id, platform)")

    rng = np.random.default_rng(seed)
    records: list[dict] = []
    for split in ("train", "validation", "test"):
        part = df.loc[df.split.astype(str).eq(split)].reset_index()
        # Original dataframe index is retained as row_idx for embedding alignment.
        part = part.rename(columns={"index": "row_idx"})
        by_user: dict[str, dict[str, int]] = {}
        for r in part[["row_idx", "unified_user_id", "platform"]].itertuples(index=False):
            by_user.setdefault(str(r.unified_user_id), {})[str(r.platform)] = int(r.row_idx)

        positives: list[tuple[int, int, str, str, str]] = []
        for uid, platform_rows in by_user.items():
            platforms = sorted(platform_rows)
            for i in range(len(platforms)):
                for j in range(i + 1, len(platforms)):
                    p1, p2 = platforms[i], platforms[j]
                    positives.append((platform_rows[p1], platform_rows[p2], uid, p1, p2))

        # Build candidate pools per ordered platform pair, then sample one negative
        # for each positive where a valid different-identity candidate exists.
        pools: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for uid, platform_rows in by_user.items():
            for p1 in sorted(platform_rows):
                for p2 in sorted(platform_rows):
                    if p1 < p2:
                        pools.setdefault((p1, p2), []).append((uid, platform_rows[p2]))

        negatives: list[tuple[int, int, str, str, str]] = []
        for a_idx, _b_idx, uid, p1, p2 in positives:
            candidates = [(other_uid, b_idx) for other_uid, b_idx in pools.get((p1, p2), [])
                          if other_uid != uid]
            if not candidates:
                continue
            other_uid, b_idx = candidates[int(rng.integers(0, len(candidates)))]
            negatives.append((a_idx, b_idx, uid, p1, p2))

        # Keep balanced classes within each split; pair construction is fixed thereafter.
        n = min(len(positives), len(negatives))
        if n == 0:
            raise ValueError(f"No balanced cross-platform pairs could be built for {split}")
        if len(positives) > n:
            positives = [positives[i] for i in rng.choice(len(positives), n, replace=False)]
        if len(negatives) > n:
            negatives = [negatives[i] for i in rng.choice(len(negatives), n, replace=False)]

        for label, rows in ((1, positives), (0, negatives)):
            for a_idx, b_idx, uid, p1, p2 in rows:
                records.append({"split": split, "a_idx": a_idx, "b_idx": b_idx,
                                "label": label, "platform_pair": f"{p1}__{p2}"})

    pairs = pd.DataFrame(records)
    pairs["pair_id"] = np.arange(len(pairs), dtype=np.int64)
    return pairs


def pair_matrix(x: np.ndarray, pairs: pd.DataFrame) -> np.ndarray:
    a = x[pairs.a_idx.to_numpy(dtype=int)]
    b = x[pairs.b_idx.to_numpy(dtype=int)]
    return np.concatenate([np.abs(a - b), a * b], axis=1).astype(np.float32)


def select_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        pred = (scores >= t).astype(int)
        value = f1_score(y, pred, average="macro", zero_division=0)
        if value > best_f1:
            best_f1, best_t = float(value), float(t)
    return best_t


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    return {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        "pr_auc": float(average_precision_score(y, scores)),
        "threshold": float(threshold),
        "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
    }


def train_predict(x: np.ndarray, pairs: pd.DataFrame, output_dir: Path, condition: str) -> dict:
    matrices = {s: pair_matrix(x, pairs.loc[pairs.split.eq(s)])
                for s in ("train", "validation", "test")}
    labels = {s: pairs.loc[pairs.split.eq(s), "label"].to_numpy(dtype=int)
              for s in ("train", "validation", "test")}

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42,
        ),
    )
    model.fit(matrices["train"], labels["train"])
    val_scores = model.predict_proba(matrices["validation"])[:, 1]
    threshold = select_threshold(labels["validation"], val_scores)
    test_scores = model.predict_proba(matrices["test"])[:, 1]
    test_metrics = metrics(labels["test"], test_scores, threshold)

    test_pairs = pairs.loc[pairs.split.eq("test")].copy()
    test_pairs["y_true"] = labels["test"]
    test_pairs["y_pred"] = (test_scores >= threshold).astype(int)
    test_pairs["score"] = test_scores
    pred_path = output_dir / f"multimodal_{condition}_test_predictions.parquet"
    test_pairs[["pair_id", "platform_pair", "label", "y_true", "y_pred", "score"]].to_parquet(pred_path, index=False)
    return {"condition": condition, "threshold": threshold, "test_metrics": test_metrics,
            "test_predictions": str(pred_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Matched Phase 6 multimodal attacker evaluation")
    ap.add_argument("--config", default="config/phase6_multimodal.json")
    args = ap.parse_args()
    cfg = load_config(args.config)

    original_path = resolve(cfg["original_features"])
    protected_path = resolve(cfg["protected_embeddings"])
    out = resolve(cfg.get("output_dir", "results/evaluation/phase6/multimodal"))
    out.mkdir(parents=True, exist_ok=True)

    original = pd.read_parquet(original_path).reset_index(drop=True)
    protected = pd.read_parquet(protected_path).reset_index(drop=True)
    keys = ["unified_user_id", "platform", "split"]
    for label, frame in (("original", original), ("protected", protected)):
        if not set(keys).issubset(frame.columns):
            raise ValueError(f"{label} artifact missing keys {keys}")
        if frame.duplicated(["unified_user_id", "platform"]).any():
            raise ValueError(f"{label} artifact has duplicate identity/platform rows")

    # Align protected rows to original keys; never rely on incidental parquet row order.
    aligned = original[keys].merge(
        protected[keys + [c for c in protected.columns if c.startswith("protected_multimodal_")]],
        on=keys, how="left", validate="one_to_one", indicator=True,
    )
    if not aligned._merge.eq("both").all():
        raise ValueError("Protected embeddings do not cover every original identity/platform/split row")
    if len(aligned) != len(original):
        raise ValueError("Original/protected row counts differ")
    pcols = [c for c in aligned.columns if c.startswith("protected_multimodal_")]
    if len(pcols) != 32:
        raise ValueError(f"Expected 32 protected multimodal dimensions, found {len(pcols)}")
    if aligned[pcols].isna().any().any():
        raise ValueError("Missing protected embeddings after key alignment")

    # Confirm split and identity assignment are identical before pair generation.
    if not np.array_equal(original[keys].astype(str).to_numpy(), aligned[keys].astype(str).to_numpy()):
        raise ValueError("Identity/platform/split alignment changed")

    x_original, original_cols = numeric_original_features(original)
    x_protected = aligned[pcols].to_numpy(dtype=np.float64)
    if not np.isfinite(x_original).all() or not np.isfinite(x_protected).all():
        raise ValueError("Non-finite values found in original or protected features")

    pairs = make_pairs(original[keys], seed=int(cfg.get("seed", 42)))
    pairs.to_parquet(out / "multimodal_fixed_pairs.parquet", index=False)

    baseline = train_predict(x_original, pairs, out, "baseline")
    protected_result = train_predict(x_protected, pairs, out, "protected")

    result = {
        "family": "multimodal",
        "dataset": "XSiteTraj",
        "task": "cross_platform_identity_pair_classification",
        "pair_population": {s: int((pairs.split == s).sum()) for s in ("train", "validation", "test")},
        "positive_negative_balance": {
            s: pairs.loc[pairs.split.eq(s), "label"].value_counts().sort_index().to_dict()
            for s in ("train", "validation", "test")
        },
        "original_feature_count": len(original_cols),
        "protected_dimension_count": len(pcols),
        "baseline": baseline,
        "protected": protected_result,
        "notes": [
            "The exact same generated pair rows are used for original and protected conditions.",
            "Baseline and protected attackers are trained independently.",
            "Thresholds are selected on validation predictions only.",
            "Test predictions are generated once after threshold selection.",
            "Pair classification is the current multimodal attack task; do not compare directly to ranking metrics from other attacker families.",
            "This adapter evaluates identity linkability, not platform classification utility.",
        ],
    }
    (out / "multimodal_phase6_results.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({"output": str(out / "multimodal_phase6_results.json"),
                      "baseline": baseline["test_metrics"],
                      "protected": protected_result["test_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
