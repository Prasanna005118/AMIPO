#!/usr/bin/env python3
"""AMIPO Phase 8 adaptive attacker suite.

Runs three matched ORIGINAL-vs-PROTECTED adaptive evaluations:
  1) Behavioural continuous sequences (Siamese GRU)
  2) Multimodal 32D representations (CatBoost pair classifier)
  3) LINKSOCIAL Unrestricted-IC pair features (CatBoost + ranking metrics)

All outputs go only to results/evaluation/phase8/attackers/.
No Phase 7 protector is rerun and no baseline result/model is overwritten.

Run:
  python scripts/run_phase8_attackers.py
Optional:
  python scripts/run_phase8_attackers.py --gru-epochs 8 --catboost-iterations 400
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/evaluation/phase8/attackers"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(4)
    except Exception:
        pass


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str))


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (score >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y, score)),
    }
    out["roc_auc"] = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")
    return out


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.r_[0.0, score, 0.5, 1.0])
    vals = [f1_score(y, score >= t, zero_division=0) for t in candidates]
    return float(candidates[int(np.argmax(vals))])


def save_predictions(folder: Path, name: str, split: str, y: np.ndarray,
                     score: np.ndarray, threshold: float, metadata: pd.DataFrame | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"y_true": y.astype(int), "score": score.astype(float),
                          "y_pred": (score >= threshold).astype(int),
                          "split": split, "prediction_index": np.arange(len(y), dtype=int)})
    if metadata is not None:
        for col in metadata.columns:
            frame[col] = metadata[col].to_numpy()
    frame.to_parquet(folder / f"{name}_{split}_predictions.parquet", index=False)
    json_write(folder / f"{name}_{split}_metrics.json", metrics(y, score, threshold))


def make_pairs(frame: pd.DataFrame, seed: int = 42) -> dict[str, list[tuple[int, int, int, str, str, str, str]]]:
    """
    Build pairs using the same protocol as attackers/temporal/attacker.py and
    attackers/behavioural/attacker.py:
      - positives: same identity, two different platforms
      - negatives: one identity's p1 record paired with another identity's p2 record
      - all pairs remain inside their existing split
    """
    rng = np.random.default_rng(seed)
    if frame[["unified_user_id", "platform", "split"]].isna().any().any():
        raise ValueError("Pair construction keys contain null values.")
    observed_splits = set(frame["split"].astype(str).unique())
    if observed_splits != {"train", "validation", "test"}:
        raise ValueError(f"Expected train/validation/test only; found {sorted(observed_splits)}")
    required = {"unified_user_id", "platform", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Pair construction missing columns: {sorted(missing)}")

    output: dict[str, list[tuple[int, int, int, str, str, str, str]]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    identity_to_split = {}
    for _, row in frame.iterrows():
        uid, split_name = str(row["unified_user_id"]), str(row["split"])
        previous = identity_to_split.setdefault(uid, split_name)
        if previous != split_name:
            raise ValueError(f"Identity {uid!r} crosses splits: {previous!r}/{split_name!r}")

    for split in ("train", "validation", "test"):
        part = frame.loc[frame["split"].astype(str) == split]
        by_user: dict[str, dict[str, int]] = {}
        for ix, row in part.iterrows():
            uid = str(row["unified_user_id"])
            platform = str(row["platform"])
            if platform in by_user.setdefault(uid, {}):
                raise ValueError(
                    f"Duplicate row for identity={uid!r}, platform={platform!r}, split={split!r}"
                )
            by_user[uid][platform] = int(ix)

        positives: list[tuple[int, int, int, str, str, str, str]] = []
        for uid, platforms in by_user.items():
            names = sorted(platforms)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    p1, p2 = names[i], names[j]
                    positives.append((platforms[p1], platforms[p2], 1, p1, p2, uid, uid))

        # Mirror the established attacker implementations: for each observed
        # same-identity platform pair, substitute a different identity's p2 row.
        negatives: list[tuple[int, int, int, str, str, str, str]] = []
        for uid, platforms in by_user.items():
            names = sorted(platforms)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    p1, p2 = names[i], names[j]
                    candidates = [
                        other_uid for other_uid, other_platforms in by_user.items()
                        if other_uid != uid and p2 in other_platforms
                    ]
                    if candidates:
                        other_uid = candidates[int(rng.integers(len(candidates)))]
                        negatives.append((
                            platforms[p1], by_user[other_uid][p2], 0, p1, p2, uid, other_uid
                        ))

        rng.shuffle(negatives)
        selected = positives + negatives[:len(positives)]
        rng.shuffle(selected)
        output[split] = selected
        diagnostics[split] = {
            "identities": len(by_user),
            "platform_rows": {
                p: sum(p in platforms for platforms in by_user.values())
                for p in sorted({p for platforms in by_user.values() for p in platforms})
            },
            "positive_pairs": len(positives),
            "negative_pairs": min(len(negatives), len(positives)),
            "selected_pairs": len(selected),
        }
        if not positives or not negatives:
            raise RuntimeError(
                f"Cannot construct both classes for split={split!r}: "
                f"{diagnostics[split]}. Need at least one cross-platform positive "
                "and another identity represented on the second platform."
            )

    return output


# ---------------- Behavioural: continuous sequence Siamese GRU ----------------
def run_behavioral(seed: int, epochs: int, batch_size: int) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader

    base_path = ROOT / "data/sequences/xsitetraj_gru.parquet"
    prot_path = ROOT / "results/protectors/research/behavioral/xsitetraj_gru_behavioral_protected.parquet"
    if not base_path.exists() or not prot_path.exists():
        return {"status": "skipped_missing_input"}

    base = pd.read_parquet(base_path).reset_index(drop=True)
    prot = pd.read_parquet(prot_path).reset_index(drop=True)
    keys = ["unified_user_id", "platform", "split"]
    for label, frame in (("baseline", base), ("protected", prot)):
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"Behavioural {label} keys are null or duplicated.")
    base = base.sort_values(keys, kind="stable").reset_index(drop=True)
    prot = prot.sort_values(keys, kind="stable").reset_index(drop=True)
    if not base[keys].equals(prot[keys]):
        raise ValueError("Behavioural protected identity/platform/split key sets differ.")
    if "features" not in base or "features" not in prot:
        raise ValueError("Behavioural sequence feature column missing.")

    def sequences(frame):
        result = []
        for value in frame.features:
            arr = np.asarray(value.tolist() if hasattr(value, "tolist") else value, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != 8 or len(arr) == 0:
                raise ValueError(f"Expected non-empty [T,8] sequence; got {arr.shape}")
            result.append(np.nan_to_num(arr, nan=0, posinf=0, neginf=0)[:128])
        return result

    pairs = make_pairs(base, seed)
    # Same row identities and pair indices are used for original and protected arms.
    class PairDS(Dataset):
        def __init__(self, seqs, rows):
            self.seqs, self.rows = seqs, rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i):
            row = self.rows[i]
            a, b, y = row[:3]
            return self.seqs[a], self.seqs[b], float(y)

    def collate(batch):
        maxlen = min(128, max(max(len(a), len(b)) for a, b, _ in batch))
        feat = 8
        aa = np.zeros((len(batch), maxlen, feat), np.float32)
        bb = np.zeros_like(aa)
        la, lb, yy = [], [], []
        for i, (a, b, y) in enumerate(batch):
            a, b = a[:maxlen], b[:maxlen]
            aa[i, :len(a)] = a; bb[i, :len(b)] = b
            la.append(len(a)); lb.append(len(b)); yy.append(y)
        return (torch.tensor(aa), torch.tensor(la), torch.tensor(bb),
                torch.tensor(lb), torch.tensor(yy, dtype=torch.float32))

    class SiameseGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.GRU(8, 48, batch_first=True)
            self.head = nn.Sequential(nn.Linear(96, 64), nn.ReLU(),
                                       nn.Dropout(.2), nn.Linear(64, 1))
        def encode(self, x, lengths):
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, h = self.encoder(packed)
            return h[-1]
        def forward(self, a, la, b, lb):
            ea, eb = self.encode(a, la), self.encode(b, lb)
            return self.head(torch.cat([torch.abs(ea-eb), ea*eb], dim=1)).squeeze(1)

    def train_arm(seqs, arm):
        seed_everything(seed)
        model = SiameseGRU()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        train_loader = DataLoader(PairDS(seqs, pairs["train"]), batch_size=batch_size,
                                  shuffle=True, collate_fn=collate)
        val_loader = DataLoader(PairDS(seqs, pairs["validation"]), batch_size=batch_size,
                                shuffle=False, collate_fn=collate)
        best, best_state = float("inf"), None
        for ep in range(epochs):
            model.train()
            for a, la, b, lb, y in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(a, la, b, lb), y)
                loss.backward()
                optimizer.step()
            model.eval(); losses = []
            with torch.no_grad():
                for a, la, b, lb, y in val_loader:
                    losses.append(float(loss_fn(model(a, la, b, lb), y)))
            vl = float(np.mean(losses))
            print(f"[behavioural/{arm}] epoch {ep+1}/{epochs} val_loss={vl:.5f}")
            if vl < best:
                best = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        def predict(split):
            loader = DataLoader(PairDS(seqs, pairs[split]), batch_size=batch_size,
                                shuffle=False, collate_fn=collate)
            scores = []
            with torch.no_grad():
                for a, la, b, lb, _ in loader:
                    scores.extend(torch.sigmoid(model(a, la, b, lb)).cpu().numpy())
            y = np.asarray([r[2] for r in pairs[split]], dtype=int)
            meta = pd.DataFrame([{
                "pair_id": f"{r[5]}::{r[6]}::{r[3]}::{r[4]}",
                "identity_a": r[5], "identity_b": r[6],
                "platform_pair": f"{r[3]}__{r[4]}"
            } for r in pairs[split]])
            return y, np.asarray(scores), meta
        yv, sv, _ = predict("validation")
        threshold = best_f1_threshold(yv, sv)
        yt, st, mt = predict("test")
        save_predictions(OUT / "behavioural", f"behavioural_{arm}", "validation", yv, sv, threshold)
        save_predictions(OUT / "behavioural", f"behavioural_{arm}", "test", yt, st, threshold, mt)
        return {"validation": metrics(yv, sv, threshold), "test": metrics(yt, st, threshold),
                "best_validation_loss": best}

    base_seq, prot_seq = sequences(base), sequences(prot)
    results = {
        "status": "completed",
        "protocol": "adaptive: independently trained on original/protected train sequences; threshold selected on corresponding validation split",
        "pair_counts": {k: len(v) for k, v in pairs.items()},
        "original": train_arm(base_seq, "original"),
        "protected": train_arm(prot_seq, "protected"),
    }
    json_write(OUT / "behavioural" / "comparison.json", results)
    return results


# ---------------- Multimodal: pairwise CatBoost on 32D embeddings --------------
def pair_matrix(X: np.ndarray, pairs: list[tuple]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    a = np.asarray([r[0] for r in pairs], dtype=int)
    b = np.asarray([r[1] for r in pairs], dtype=int)
    y = np.asarray([r[2] for r in pairs], dtype=int)
    feats = np.concatenate([np.abs(X[a] - X[b]), X[a] * X[b]], axis=1)
    meta = pd.DataFrame({
        "pair_id": [f"{r[5]}::{r[6]}::{r[3]}::{r[4]}" for r in pairs],
        "identity_a": [r[5] for r in pairs],
        "identity_b": [r[6] for r in pairs],
        "platform_pair": [f"{r[3]}__{r[4]}" for r in pairs]})
    return feats.astype(np.float32), y, meta


def run_embedding_attacker(seed: int, iterations: int) -> dict[str, Any]:
    base_path = ROOT / "data/multimodal/xsitetraj_features.parquet"
    prot_path = ROOT / "results/protectors/research/multimodal/xsitetraj_multimodal_representations_protected.parquet"
    if not base_path.exists() or not prot_path.exists():
        return {"status": "skipped_missing_input"}
    base = pd.read_parquet(base_path).reset_index(drop=True)
    prot = pd.read_parquet(prot_path).reset_index(drop=True)
    keys = ["unified_user_id", "platform", "split"]
    for label, frame in (("baseline", base), ("protected", prot)):
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"Multimodal {label} keys are null or duplicated.")
    base = base.sort_values(keys, kind="stable").reset_index(drop=True)
    prot = prot.sort_values(keys, kind="stable").reset_index(drop=True)
    if not base[keys].equals(prot[keys]):
        raise ValueError("Multimodal protected identity/platform/split key sets differ.")
    bcols = [c for c in base.select_dtypes(include=[np.number]).columns
             if c not in {"source_user_id", "record_count"}]
    pcols = sorted(c for c in prot.columns if c.startswith("protected_multimodal_"))
    if len(pcols) != 32:
        raise ValueError(f"Expected 32 protected embedding dimensions; found {len(pcols)}")
    # Use the exact same row-level identity/platform pair construction in both arms.
    pairs = make_pairs(base, seed)
    results = {"status": "completed", "protocol": "adaptive CatBoost pair attacker",
               "embedding_dimensions": len(pcols), "pair_counts": {k: len(v) for k, v in pairs.items()}}

    def arm(X, label):
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0, posinf=0, neginf=0)
        matrices = {s: pair_matrix(X, pairs[s]) for s in ("train", "validation", "test")}
        model = CatBoostClassifier(
            iterations=iterations, depth=7, learning_rate=0.04,
            loss_function="Logloss", eval_metric="AUC", random_seed=seed,
            verbose=False, thread_count=4, allow_writing_files=False,
            auto_class_weights="Balanced",
        )
        model.fit(matrices["train"][0], matrices["train"][1],
                  eval_set=(matrices["validation"][0], matrices["validation"][1]),
                  early_stopping_rounds=50, verbose=False)
        yv, sv = matrices["validation"][1], model.predict_proba(matrices["validation"][0])[:, 1]
        threshold = best_f1_threshold(yv, sv)
        yt, st, mt = matrices["test"][1], model.predict_proba(matrices["test"][0])[:, 1], matrices["test"][2]
        save_predictions(OUT / "multimodal", f"multimodal_{label}", "validation", yv, sv, threshold)
        save_predictions(OUT / "multimodal", f"multimodal_{label}", "test", yt, st, threshold, mt)
        model.save_model(str(OUT / "multimodal" / f"multimodal_{label}.cbm"))
        return {"validation": metrics(yv, sv, threshold), "test": metrics(yt, st, threshold),
                "best_iteration": int(model.get_best_iteration())}
    results["original"] = arm(base[bcols].to_numpy(dtype=np.float32), "original")
    results["protected"] = arm(prot[pcols].to_numpy(dtype=np.float32), "protected")
    json_write(OUT / "multimodal" / "comparison.json", results)
    return results


# ---------------- LINKSOCIAL Unrestricted IC: CatBoost + ranking ---------------
def ranking_metrics(frame: pd.DataFrame, score_col: str = "score") -> dict[str, Any]:
    query_key = "identity_a" if "identity_a" in frame.columns else "profile_a"
    query_cols = ["platform_pair", query_key] if "platform_pair" in frame.columns and query_key in frame.columns else []
    if len(query_cols) != 2:
        return {"status": "unavailable", "reason": "Requires platform_pair and identity_a (or profile_a) query columns"}
    ap, rr, p1, coverage = [], [], [], 0
    invalid_groups = 0
    candidate_col = "identity_b" if "identity_b" in frame.columns else ("profile_b" if "profile_b" in frame.columns else None)
    for _, group in frame.groupby(query_cols, sort=False):
        if len(group) != 3 or set(group.label.astype(int).unique()) != {0, 1} or int(group.label.sum()) != 1:
            invalid_groups += 1
            continue
        if candidate_col and (group[candidate_col].isna().any() or group[candidate_col].duplicated().any()):
            invalid_groups += 1
            continue
        ordered = group.sort_values(score_col, ascending=False)
        ranks = np.flatnonzero(ordered.label.to_numpy() == 1)
        if len(ranks) != 1:
            continue
        rank = int(ranks[0]) + 1
        ap.append(1.0 / rank)
        rr.append(1.0 / rank)
        p1.append(float(rank == 1))
        coverage += 1
    return {"status": "computed" if coverage else "unavailable",
            "eligible_queries": coverage, "invalid_query_groups": invalid_groups,
            "candidate_group_size": 3, "positive_candidates_per_query": 1,
            "map": float(np.mean(ap)) if ap else None,
            "mrr": float(np.mean(rr)) if rr else None,
            "precision_at_1": float(np.mean(p1)) if p1 else None}


def run_ic_attacker(seed: int, iterations: int) -> dict[str, Any]:
    base_path = ROOT / "data/cross_platform/linksocial/pair_features.parquet"
    prot_path = ROOT / "results/protectors/research/cross_platform/linksocial_pair_features_ic_protected.parquet"
    if not prot_path.exists():
        # Older runner may have stored this artifact under a different name.
        candidates = list((ROOT / "results/protectors/research").rglob("*linksocial*ic*protected*.parquet"))
        if len(candidates) == 1:
            prot_path = candidates[0]
    if not base_path.exists() or not prot_path.exists():
        return {"status": "skipped_missing_input", "protected_path_checked": str(prot_path)}
    base = pd.read_parquet(base_path).reset_index(drop=True)
    prot = pd.read_parquet(prot_path).reset_index(drop=True)
    if "split" not in base or "split" not in prot or "pair_id" not in base or "pair_id" not in prot:
        raise ValueError("LINKSOCIAL pair features require pair_id and split columns.")
    if base[["pair_id", "split", "label"]].isna().any().any() or prot[["pair_id", "split", "label"]].isna().any().any():
        raise ValueError("LINKSOCIAL pair identity/split/label keys contain nulls.")
    if base.pair_id.duplicated().any() or prot.pair_id.duplicated().any():
        raise ValueError("LINKSOCIAL pair_id must be unique in both arms.")
    for label, frame in (("original", base), ("protected", prot)):
        query_key = "identity_a" if "identity_a" in frame.columns else "profile_a"
        candidate_key = "identity_b" if "identity_b" in frame.columns else "profile_b"
        required_query = {"platform_pair", query_key, candidate_key}
        if not required_query.issubset(frame.columns):
            raise ValueError(f"LINKSOCIAL {label} missing ranking candidate keys: {sorted(required_query-set(frame.columns))}")
        if frame[list(required_query)].isna().any().any():
            raise ValueError(f"LINKSOCIAL {label} ranking candidate keys contain nulls.")
    meta_cols = {"pair_id", "split", "platform_pair", "identity_a", "identity_b",
                 "profile_a", "profile_b", "label", "negative_type"}
    fcols = [c for c in base.select_dtypes(include=[np.number]).columns if c not in meta_cols]
    pcols = [c for c in prot.select_dtypes(include=[np.number]).columns if c not in meta_cols]
    # Align protected features to baseline feature order; do not use identifiers as model inputs.
    common = [c for c in fcols if c in pcols]
    if not common:
        raise ValueError("No common numeric LINKSOCIAL pair features between original and IC artifact.")
    pair_keys = [c for c in ("pair_id", "split", "platform_pair", "identity_a", "identity_b",
                             "profile_a", "profile_b", "label") if c in base.columns and c in prot.columns]
    if "pair_id" not in pair_keys:
        raise ValueError("IC original/protected artifacts require pair_id for strict alignment.")
    for label, frame in (("original", base), ("protected", prot)):
        if frame[pair_keys].isna().any().any() or frame.duplicated(["pair_id"]).any():
            raise ValueError(f"IC {label} pair keys are null or pair_id is duplicated.")
    base = base.sort_values("pair_id", kind="stable").reset_index(drop=True)
    prot = prot.sort_values("pair_id", kind="stable").reset_index(drop=True)
    if len(base) != len(prot) or not base[pair_keys].equals(prot[pair_keys]):
        raise ValueError("Original/protected IC pair identities, labels, or splits differ.")
    results = {"status": "completed", "protocol": "adaptive CatBoost; original/protected arms independently trained",
               "feature_count": len(common), "protected_artifact": str(prot_path.relative_to(ROOT))}
    def arm(frame, label):
        X = frame[common].to_numpy(dtype=np.float32)
        X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
        splits = {s: np.flatnonzero(frame.split.astype(str).to_numpy() == s)
                  for s in ("train", "validation", "test")}
        y = frame.label.to_numpy(dtype=int)
        model = CatBoostClassifier(
            iterations=iterations, depth=7, learning_rate=0.04,
            loss_function="Logloss", eval_metric="AUC", random_seed=seed,
            verbose=False, thread_count=4, allow_writing_files=False,
            auto_class_weights="Balanced",
        )
        model.fit(X[splits["train"]], y[splits["train"]],
                  eval_set=(X[splits["validation"]], y[splits["validation"]]),
                  early_stopping_rounds=50, verbose=False)
        sv = model.predict_proba(X[splits["validation"]])[:, 1]
        threshold = best_f1_threshold(y[splits["validation"]], sv)
        st = model.predict_proba(X[splits["test"]])[:, 1]
        val_frame = frame.iloc[splits["validation"]].copy()
        val_frame["score"] = sv
        test_frame = frame.iloc[splits["test"]].copy()
        test_frame["score"] = st
        save_predictions(OUT / "unrestricted_ic", f"linksocial_ic_{label}",
                         "validation", y[splits["validation"]], sv, threshold,
                         val_frame[[c for c in ("pair_id", "platform_pair", "profile_a", "identity_a", "identity_b") if c in val_frame]])
        save_predictions(OUT / "unrestricted_ic", f"linksocial_ic_{label}",
                         "test", y[splits["test"]], st, threshold,
                         test_frame[[c for c in ("pair_id", "platform_pair", "profile_a", "identity_a", "identity_b") if c in test_frame]])
        model.save_model(str(OUT / "unrestricted_ic" / f"linksocial_ic_{label}.cbm"))
        return {"validation": metrics(y[splits["validation"]], sv, threshold),
                "test": metrics(y[splits["test"]], st, threshold),
                "test_ranking": ranking_metrics(test_frame[[c for c in ("platform_pair", "identity_a", "profile_a", "label", "score") if c in test_frame]]),
                "best_iteration": int(model.get_best_iteration())}
    results["original"] = arm(base, "original")
    results["protected"] = arm(prot, "protected")
    json_write(OUT / "unrestricted_ic" / "comparison.json", results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-root", type=Path, default=OUT)
    ap.add_argument("--gru-epochs", type=int, default=8)
    ap.add_argument("--gru-batch-size", type=int, default=64)
    ap.add_argument("--catboost-iterations", type=int, default=500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    report: dict[str, Any] = {
        "phase": 8, "evaluation_type": "adaptive attacker comparisons",
        "seed": args.seed, "random_seeds": {"python": args.seed, "numpy": args.seed, "torch": args.seed, "catboost": args.seed},
        "gru_epochs": args.gru_epochs, "gru_batch_size": args.gru_batch_size,
        "catboost_iterations": args.catboost_iterations,
        "warning": "These are adaptive attackers trained separately on original/protected training splits. They are not frozen-attacker evaluations.",
        "results": {},
    }
    jobs = [
        ("behavioural_continuous", lambda: run_behavioral(args.seed, args.gru_epochs, args.gru_batch_size)),
        ("multimodal_embeddings", lambda: run_embedding_attacker(args.seed, args.catboost_iterations)),
        ("unrestricted_ic_linksocial", lambda: run_ic_attacker(args.seed, args.catboost_iterations)),
    ]
    for name, fn in jobs:
        print(f"\n===== Phase 8: {name} =====", flush=True)
        try:
            report["results"][name] = fn()
            print(f"[{name}] {report['results'][name].get('status', 'done')}", flush=True)
        except Exception as exc:
            report["results"][name] = {"status": "failed", "error": repr(exc)}
            print(f"[{name}] FAILED: {exc!r}", flush=True)
    json_write(OUT / "phase8_adaptive_attacker_suite.json", report)
    print(f"\nPhase 8 adaptive attacker suite written to: {OUT}")
    print("Inspect phase8_adaptive_attacker_suite.json and each subfolder's comparison.json.")


if __name__ == "__main__":
    main()
