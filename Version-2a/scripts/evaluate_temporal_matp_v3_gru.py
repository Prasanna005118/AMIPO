#!/usr/bin/env python3
"""Five-seed paired Siamese-GRU evaluation of MATP-v3 mild/moderate/strong.

Reuses the project's existing attackers.temporal.attacker implementation.
Baseline and all three protected arms share the exact same pair indices per seed.
Each arm is independently trained from the same seed, matching the prior AR(1)
paired evaluation protocol. Outputs are isolated under results/evaluation/temporal_matp_v3_gru.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from attackers.temporal.attacker import SiameseGRU, PairSequenceDataset, collate_sequences
from attackers.common import ROOT

BASELINE = ROOT / "data/sequences/xsitetraj_gru.parquet"
PROTECTED_ROOT = ROOT / "results/protectors/research/temporal/matp_v3"
OUTPUT_ROOT = ROOT / "results/evaluation/temporal_matp_v3_gru"
PROFILES = ("mild", "moderate", "strong")
SEEDS = (42, 123, 2026, 7, 99)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sequences(path: Path) -> tuple[pd.DataFrame, list[np.ndarray]]:
    frame = pd.read_parquet(path).reset_index(drop=True)
    required = {"unified_user_id", "platform", "split", "features"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    sequences = []
    for i, row in enumerate(frame.itertuples(index=False)):
        arr = np.stack([np.asarray(step, dtype=np.float32) for step in row.features])
        if arr.ndim != 2 or arr.shape[1] != 8 or len(arr) == 0:
            raise ValueError(f"{path}: invalid feature shape at row {i}: {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{path}: non-finite feature value at row {i}")
        sequences.append(arr)
    return frame, sequences


def validate_alignment(base: pd.DataFrame, protected: pd.DataFrame, path: Path) -> None:
    keys = ["unified_user_id", "platform", "split"]
    if len(base) != len(protected):
        raise ValueError(f"{path}: baseline/protected row counts differ")
    if not base[keys].reset_index(drop=True).equals(protected[keys].reset_index(drop=True)):
        raise ValueError(f"{path}: identity/platform/split row order differs")
    for col in ("record_ids", "sequence_length"):
        if col in base.columns and col in protected.columns:
            for i, (a, b) in enumerate(zip(base[col], protected[col])):
                equal = list(a) == list(b) if col == "record_ids" else int(a) == int(b)
                if not equal:
                    raise ValueError(f"{path}: {col} differs at row {i}")


def make_pairs(index: pd.DataFrame, seed: int) -> dict[str, list[tuple[int, int, int]]]:
    rng = np.random.default_rng(seed)
    result = {}
    for split in ("train", "validation", "test"):
        part = index[index.split == split]
        users: dict[object, dict[object, int]] = {}
        for row in part.itertuples(index=False):
            users.setdefault(row.unified_user_id, {})[row.platform] = row.idx
        positive, negative = [], []
        user_ids = list(users)
        for uid, platforms in users.items():
            ps = sorted(platforms)
            for i in range(len(ps)):
                for j in range(i + 1, len(ps)):
                    p1, p2 = ps[i], ps[j]
                    positive.append((platforms[p1], platforms[p2], 1))
                    candidates = [u for u in user_ids if u != uid and p2 in users[u]]
                    if candidates:
                        other = candidates[int(rng.integers(len(candidates)))]
                        negative.append((platforms[p1], users[other][p2], 0))
        rng.shuffle(negative)
        pairs = positive + negative[:len(positive)]
        rng.shuffle(pairs)
        result[split] = pairs
    return result


def metrics_for(y: np.ndarray, scores: np.ndarray) -> dict:
    pred = (scores >= 0.5).astype(int)
    return {
        "n_pairs": int(len(y)),
        "positive_pairs": int(y.sum()),
        "negative_pairs": int(len(y) - y.sum()),
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, scores)) if len(np.unique(y)) == 2 else None,
    }


def run_arm(label: str, sequences: list[np.ndarray], pairs: dict,
            args: argparse.Namespace, output_dir: Path) -> dict:
    seed_everything(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = SiameseGRU(input_size=8, hidden=48)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    train_ds = PairSequenceDataset(sequences, pairs["train"])
    val_ds = PairSequenceDataset(sequences, pairs["validation"])
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_sequences, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_sequences)

    best_loss, best_state = float("inf"), None
    for epoch in range(args.epochs):
        model.train()
        for a, la, b, lb, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(a, la, b, lb), y)
            loss.backward()
            optimizer.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for a, la, b, lb, y in val_loader:
                losses.append(loss_fn(model(a, la, b, lb), y).item())
        val_loss = float(np.mean(losses)) if losses else float("inf")
        print(f"[{label}] epoch {epoch + 1}/{args.epochs}: val_loss={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"{label}: no best model state")
    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "seed": args.seed,
                "best_validation_loss": best_loss, "epochs": args.epochs,
                "batch_size": args.batch_size, "learning_rate": args.lr},
               output_dir / "model.pt")

    result = {"best_validation_loss": best_loss, "splits": {}}
    model.eval()
    for split in ("validation", "test"):
        split_pairs = pairs[split]
        loader = DataLoader(PairSequenceDataset(sequences, split_pairs),
                            batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_sequences)
        ys, scores = [], []
        with torch.no_grad():
            for a, la, b, lb, y in loader:
                scores.extend(torch.sigmoid(model(a, la, b, lb)).cpu().numpy().tolist())
                ys.extend(y.cpu().numpy().tolist())
        y_arr = np.asarray(ys, dtype=np.int64)
        score_arr = np.asarray(scores, dtype=np.float64)
        result["splits"][split] = metrics_for(y_arr, score_arr)
        pd.DataFrame({
            "pair_index": np.arange(len(split_pairs)),
            "sequence_idx_a": [p[0] for p in split_pairs],
            "sequence_idx_b": [p[1] for p in split_pairs],
            "label": y_arr, "score": score_arr,
            "prediction": (score_arr >= 0.5).astype(int),
        }).to_parquet(output_dir / f"{split}_predictions.parquet", index=False)
        with (output_dir / f"{split}.json").open("w") as f:
            json.dump(result["splits"][split], f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--protected-root", type=Path, default=PROTECTED_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate seeds supplied")
    for profile in PROFILES:
        path = args.protected_root / profile / "xsitetraj_matp_features.parquet"
        if not path.exists():
            raise FileNotFoundError(path)

    base_frame, base_sequences = load_sequences(args.baseline)
    protected_data = {}
    for profile in PROFILES:
        path = args.protected_root / profile / "xsitetraj_matp_features.parquet"
        frame, seqs = load_sequences(path)
        validate_alignment(base_frame, frame, path)
        protected_data[profile] = seqs

    index = pd.DataFrame({"unified_user_id": base_frame["unified_user_id"],
                          "platform": base_frame["platform"], "split": base_frame["split"],
                          "idx": np.arange(len(base_frame))})
    args.output.mkdir(parents=True, exist_ok=True)
    summary_rows, run_records = [], []
    print(f"Aligned sequences: {len(index):,}")
    print(f"Profiles: {list(PROFILES)} | Seeds: {list(args.seeds)}")
    print("Within each seed, all four arms share the exact same pair indices.")

    for seed in args.seeds:
        args.seed = seed
        pairs = make_pairs(index, seed)
        seed_dir = args.output / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 16} SEED {seed} {'=' * 16}", flush=True)
        print("Pair counts:", {k: len(v) for k, v in pairs.items()}, flush=True)
        baseline = run_arm("baseline", base_sequences, pairs, args, seed_dir / "baseline")
        protected_results = {}
        for profile in PROFILES:
            protected_results[profile] = run_arm(
                profile, protected_data[profile], pairs, args, seed_dir / profile
            )
        for profile in PROFILES:
            comp = {"seed": seed, "profile": profile, "pair_counts": {k: len(v) for k, v in pairs.items()},
                    "baseline": baseline, "protected": protected_results[profile],
                    "delta_protected_minus_baseline": {}}
            for split in ("validation", "test"):
                comp["delta_protected_minus_baseline"][split] = {}
                for metric, base_value in baseline["splits"][split].items():
                    prot_value = protected_results[profile]["splits"][split][metric]
                    if isinstance(base_value, (int, float)) and isinstance(prot_value, (int, float)):
                        delta = prot_value - base_value
                        comp["delta_protected_minus_baseline"][split][metric] = delta
                        summary_rows.append({"seed": seed, "profile": profile, "split": split,
                                             "metric": metric, "baseline": base_value,
                                             "protected": prot_value,
                                             "delta_protected_minus_baseline": delta})
            with (seed_dir / f"{profile}_comparison.json").open("w") as f:
                json.dump(comp, f, indent=2)
            run_records.append(comp)
            print(f"{profile} test deltas:", comp["delta_protected_minus_baseline"]["test"], flush=True)

    per_seed = pd.DataFrame(summary_rows)
    per_seed.to_csv(args.output / "per_seed_metrics.csv", index=False)
    aggregate_rows = []
    for (profile, split, metric), group in per_seed.groupby(["profile", "split", "metric"], sort=True):
        row = {"profile": profile, "split": split, "metric": metric, "n_seeds": int(len(group))}
        for col in ("baseline", "protected", "delta_protected_minus_baseline"):
            vals = group[col].astype(float)
            row[f"{col}_mean"] = float(vals.mean())
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        aggregate_rows.append(row)
    pd.DataFrame(aggregate_rows).to_csv(args.output / "aggregate_metrics.csv", index=False)
    report = {"baseline_dataset": str(args.baseline), "protected_root": str(args.protected_root),
              "profiles": list(PROFILES), "seeds": list(args.seeds), "epochs": args.epochs,
              "batch_size": args.batch_size, "learning_rate": args.lr,
              "sequence_count": len(index), "runs": run_records,
              "aggregate_metrics": aggregate_rows}
    with (args.output / "multi_profile_comparison.json").open("w") as f:
        json.dump(report, f, indent=2)
    print("\nAGGREGATE TEST RESULTS", flush=True)
    for row in aggregate_rows:
        if row["split"] == "test":
            print(f"{row['profile']:8s} {row['metric']:18s} "
                  f"baseline={row['baseline_mean']:.6f} ± {row['baseline_std']:.6f} | "
                  f"protected={row['protected_mean']:.6f} ± {row['protected_std']:.6f} | "
                  f"delta={row['delta_protected_minus_baseline_mean']:+.6f} "
                  f"± {row['delta_protected_minus_baseline_std']:.6f}", flush=True)
    print(f"\nResults: {args.output}", flush=True)


if __name__ == "__main__":
    main()
