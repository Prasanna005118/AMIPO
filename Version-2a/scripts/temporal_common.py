from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# When copied into AMIPO/scripts, this resolves to the AMIPO workspace root.
if ROOT.name == "scripts":
    ROOT = ROOT.parent
BASELINE = ROOT / "data/sequences/xsitetraj_gru.parquet"
NEW_ROOT = ROOT / "results/protectors/research/temporal/new_candidates"
EVAL_ROOT = ROOT / "results/evaluation/temporal_research_suite"
SEEDS = (42, 123, 2026, 7, 99)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists(): raise FileNotFoundError(path)
    frame = pd.read_parquet(path).reset_index(drop=True)
    required = {"unified_user_id", "platform", "split", "sequence_length", "timestamps", "features"}
    missing = required - set(frame.columns)
    if missing: raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


def parse_ts(values):
    ts = pd.to_datetime(list(values), utc=True, errors="coerce")
    if len(ts) == 0 or ts.isna().any(): raise ValueError("Empty/invalid timestamps")
    ts = ts.as_unit("ns")
    if len(ts) > 1 and np.any(np.diff(ts.asi8) < 0): raise ValueError("Non-monotonic timestamps")
    return ts


def gaps_seconds(ts: pd.DatetimeIndex) -> np.ndarray:
    sec = ts.as_unit("ns").asi8.astype(np.float64) / 1e9
    return np.maximum(np.diff(sec, prepend=sec[0]), 0.0)


def rebuild_features(original, ts: pd.DatetimeIndex) -> np.ndarray:
    arr = np.stack([np.asarray(x, dtype=np.float32) for x in original]).copy()
    if arr.ndim != 2 or arr.shape[1] != 8 or len(arr) != len(ts):
        raise ValueError(f"Bad feature/timestamp alignment: {arr.shape} vs {len(ts)}")
    hours = ts.hour.to_numpy(dtype=np.float64)
    weekdays = ts.day_of_week.to_numpy(dtype=np.float64)
    gaps = gaps_seconds(ts)
    arr[:, 2] = np.sin(2*np.pi*hours/24).astype(np.float32)
    arr[:, 3] = np.cos(2*np.pi*hours/24).astype(np.float32)
    arr[:, 4] = np.sin(2*np.pi*weekdays/7).astype(np.float32)
    arr[:, 5] = np.cos(2*np.pi*weekdays/7).astype(np.float32)
    arr[:, 6] = np.log1p(gaps).astype(np.float32)
    return arr


def save_protected(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def pair_index(frame: pd.DataFrame, seed: int):
    """Same pair-generation logic as evaluate_temporal_matp_v3_gru.py."""
    rng = np.random.default_rng(seed)
    idx = pd.DataFrame({"unified_user_id": frame.unified_user_id,
                        "platform": frame.platform, "split": frame.split,
                        "idx": np.arange(len(frame))})
    result = {}
    for split in ("train", "validation", "test"):
        part = idx[idx.split == split]
        users = {}
        for row in part.itertuples(index=False):
            users.setdefault(row.unified_user_id, {})[row.platform] = row.idx
        positive, negative = [], []
        uids = list(users)
        for uid, plats in users.items():
            ps = sorted(plats)
            for i in range(len(ps)):
                for j in range(i+1, len(ps)):
                    p1, p2 = ps[i], ps[j]
                    positive.append((plats[p1], plats[p2], 1))
                    candidates = [u for u in uids if u != uid and p2 in users[u]]
                    if candidates:
                        other = candidates[int(rng.integers(len(candidates)))]
                        negative.append((plats[p1], users[other][p2], 0))
        rng.shuffle(negative)
        pairs = positive + negative[:len(positive)]
        rng.shuffle(pairs)
        result[split] = pairs
    return result


def sequences_from_frame(frame: pd.DataFrame):
    out=[]
    for i, row in enumerate(frame.itertuples(index=False)):
        arr=np.stack([np.asarray(x,dtype=np.float32) for x in row.features])
        if arr.ndim != 2 or arr.shape[1] != 8 or len(arr)==0 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid feature array at row {i}: {arr.shape}")
        out.append(arr)
    return out


def metrics(y, scores):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
        recall_score, f1_score, roc_auc_score, average_precision_score)
    y=np.asarray(y,dtype=int); scores=np.asarray(scores,dtype=float); pred=(scores>=.5).astype(int)
    return {"n_pairs":int(len(y)),"accuracy":float(accuracy_score(y,pred)),
        "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
        "precision":float(precision_score(y,pred,zero_division=0)),
        "recall":float(recall_score(y,pred,zero_division=0)),
        "f1":float(f1_score(y,pred,zero_division=0)),
        "roc_auc":float(roc_auc_score(y,scores)),
        "average_precision":float(average_precision_score(y,scores))}


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,default=str))
