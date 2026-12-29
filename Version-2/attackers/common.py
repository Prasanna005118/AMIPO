from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "attackers"
MODELS = ROOT / "results" / "models"
PREDICTIONS = RESULTS / "predictions"
METRICS = RESULTS / "metrics"

for path in (RESULTS, MODELS, PREDICTIONS, METRICS):
    path.mkdir(parents=True, exist_ok=True)

SEED = 42

def evaluate(y_true, y_pred, y_score=None):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return result

def save_result(name, split, y, pred, score=None, metadata=None):
    metrics = evaluate(y, pred, score)
    METRICS.mkdir(parents=True, exist_ok=True)
    with (METRICS / f"{name}_{split}.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    frame = pd.DataFrame({"y_true": np.asarray(y), "y_pred": np.asarray(pred)})
    if score is not None:
        frame["score"] = np.asarray(score)
    if metadata is not None:
        for col in metadata.columns:
            frame[col] = metadata[col].to_numpy()
    frame.to_parquet(PREDICTIONS / f"{name}_{split}.parquet", index=False)
    print(f"{name:18s} {split:10s} " + " | ".join(f"{k}={v:.4f}" for k,v in metrics.items()))
    return metrics

def make_identity_pairs(frame, sequence_column, max_negatives_per_positive=1, seed=SEED):
    """Build balanced cross-platform pairs within the existing identity split."""
    rng = np.random.default_rng(seed)
    records = []
    for split in ("train", "validation", "test"):
        part = frame[frame["split"] == split]
        by_user = {}
        for row in part.itertuples(index=False):
            by_user.setdefault(row.unified_user_id, {})[row.platform] = getattr(row, sequence_column)
        positives = []
        for uid, platforms in by_user.items():
            keys = sorted(platforms)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    positives.append((uid, keys[i], keys[j], platforms[keys[i]], platforms[keys[j]], 1))
        if not positives:
            continue
        # Match negatives to observed platform combinations; identities never cross splits.
        users_by_platform = {}
        for uid, platforms in by_user.items():
            for platform, seq in platforms.items():
                users_by_platform.setdefault(platform, []).append((uid, seq))
        negatives = []
        for _, p1, p2, _, _, _ in positives:
            left, right = users_by_platform[p1], users_by_platform[p2]
            if len(left) < 2 or len(right) < 2:
                continue
            attempts = 0
            while attempts < 30:
                ua, sa = left[rng.integers(len(left))]
                ub, sb = right[rng.integers(len(right))]
                if ua != ub:
                    negatives.append((ua, p1, p2, sa, sb, 0))
                    break
                attempts += 1
        rng.shuffle(negatives)
        negatives = negatives[:len(positives) * max_negatives_per_positive]
        selected = positives + negatives
        rng.shuffle(selected)
        for ua, p1, p2, a, b, label in selected:
            records.append((split, ua, p1, p2, a, b, label))
    return records

def numeric_feature_columns(frame, excluded):
    return [
        c for c in frame.select_dtypes(include=[np.number]).columns
        if c not in excluded
    ]
