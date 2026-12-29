#!/usr/bin/env python3
"""Paired baseline vs AR(1)-protected evaluation for the XSITETRAJ Siamese GRU."""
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

DEFAULT_BASELINE = ROOT / "data/sequences/xsitetraj_gru.parquet"
DEFAULT_PROTECTED = ROOT / "results/protectors/research/temporal/xsitetraj_gru_temporal_features_protected.parquet"
OUTPUT_ROOT = ROOT / "results/evaluation/temporal_ar1_gru"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sequences(path):
    frame = pd.read_parquet(path).reset_index(drop=True)
    required = {"unified_user_id", "platform", "split", "features"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    sequences = []
    for i, row in enumerate(frame.itertuples(index=False)):
        # Parquet stores each sequence as a list of 8-element event vectors.
        # Stack the vectors explicitly; np.asarray(list_of_arrays) can fail
        # when the parquet engine returns an object array of nested values.
        arr = np.stack([
            np.asarray(step, dtype=np.float32)
            for step in row.features
        ])
        if arr.ndim != 2 or arr.shape[1] != 8 or len(arr) == 0:
            raise ValueError(f"{path}: invalid feature shape at row {i}: {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{path}: non-finite feature value at row {i}")
        sequences.append(arr)
    return frame, sequences


def validate_alignment(base, protected):
    keys = ["unified_user_id", "platform", "split"]
    if len(base) != len(protected):
        raise ValueError("Baseline/protected row counts differ.")
    if not base[keys].reset_index(drop=True).equals(protected[keys].reset_index(drop=True)):
        raise ValueError("Identity/platform/split row order differs; refusing unmatched comparison.")
    for col in ("record_ids", "sequence_length"):
        if col in base.columns and col in protected.columns:
            for i, (a, b) in enumerate(zip(base[col], protected[col])):
                if col == "record_ids":
                    equal = list(a) == list(b)
                else:
                    equal = a == b
                if not equal:
                    raise ValueError(f"{col} differs at row {i}.")


def make_pairs(index, seed):
    """Create pairs once so both arms use exactly the same examples."""
    rng = np.random.default_rng(seed)
    result = {}
    for split in ("train", "validation", "test"):
        part = index[index.split == split]
        users = {}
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


def metrics_for(y, scores):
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


def run_arm(label, sequences, pairs, args, output_dir):
    seed_everything(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = SiameseGRU(input_size=int(sequences[0].shape[1]), hidden=48)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    train_ds = PairSequenceDataset(sequences, pairs["train"])
    val_ds = PairSequenceDataset(sequences, pairs["validation"])
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_sequences, generator=generator,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_sequences,
    )

    best_loss, best_state = float("inf"), None
    for epoch in range(args.epochs):
        model.train()
        for a, la, b, lb, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(a, la, b, lb), y)
            loss.backward()
            optimizer.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for a, la, b, lb, y in val_loader:
                val_losses.append(loss_fn(model(a, la, b, lb), y).item())
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
        print(f"[{label}] epoch {epoch + 1}/{args.epochs}: val_loss={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError(f"{label}: no best model state.")
    model.load_state_dict(best_state)
    torch.save({
        "state_dict": model.state_dict(), "arm": label, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "best_validation_loss": best_loss,
    }, output_dir / "model.pt")

    result = {"best_validation_loss": best_loss, "splits": {}}
    model.eval()
    for split in ("validation", "test"):
        split_pairs = pairs[split]
        loader = DataLoader(
            PairSequenceDataset(sequences, split_pairs),
            batch_size=args.batch_size, shuffle=False, collate_fn=collate_sequences,
        )
        y_values, score_values = [], []
        with torch.no_grad():
            for a, la, b, lb, y in loader:
                score_values.extend(torch.sigmoid(model(a, la, b, lb)).cpu().numpy())
                y_values.extend(y.cpu().numpy())
        y = np.asarray(y_values, dtype=np.int64)
        scores = np.asarray(score_values, dtype=np.float64)
        split_metrics = metrics_for(y, scores)
        result["splits"][split] = split_metrics
        pd.DataFrame({
            "pair_index": np.arange(len(split_pairs)),
            "sequence_idx_a": [p[0] for p in split_pairs],
            "sequence_idx_b": [p[1] for p in split_pairs],
            "label": y, "score": scores, "prediction": (scores >= 0.5).astype(int),
        }).to_parquet(output_dir / f"{split}_predictions.parquet", index=False)
        with (output_dir / f"{split}.json").open("w") as f:
            json.dump(split_metrics, f, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Five-seed paired feature-group ablation for the temporal AR(1) protector."
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--protected", type=Path, default=DEFAULT_PROTECTED)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/evaluation/temporal_ar1_gru_ablation",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        default=[42, 123, 2026, 7, 99],
    )
    args = parser.parse_args()

    if not args.baseline.exists():
        raise FileNotFoundError(args.baseline)
    if not args.protected.exists():
        raise FileNotFoundError(args.protected)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds contains duplicates.")

    base_frame, base_sequences = load_sequences(args.baseline)
    protected_frame, protected_sequences = load_sequences(args.protected)
    validate_alignment(base_frame, protected_frame)

    # Indices correspond to the documented 8D sequence representation:
    # lat, lon, hour_sin, hour_cos, weekday_sin, weekday_cos, log_gap, log_distance.
    feature_groups = {
        "full": {
            "indices": [0, 1, 2, 3, 4, 5, 6, 7],
            "description": "All eight original features.",
        },
        "spatial_only": {
            "indices": [0, 1, 7],
            "description": "Latitude, longitude, and log_distance.",
        },
        "temporal_only": {
            "indices": [2, 3, 4, 5, 6],
            "description": "Hour/weekday cyclic features and log_gap.",
        },
    }

    index = pd.DataFrame({
        "unified_user_id": base_frame["unified_user_id"],
        "platform": base_frame["platform"],
        "split": base_frame["split"],
        "idx": np.arange(len(base_frame)),
    })

    args.output.mkdir(parents=True, exist_ok=True)
    run_records = []
    summary_rows = []

    print(f"Aligned sequences: {len(index):,}")
    print(f"Seeds: {args.seeds}")
    print("Feature groups:", {k: v["indices"] for k, v in feature_groups.items()})
    print("Within each seed/group, baseline and protected arms use identical pair indices.")

    for seed in args.seeds:
        args.seed = seed
        pairs = make_pairs(index, seed)
        print(f"\n{'=' * 16} SEED {seed} {'=' * 16}")
        print("Pair counts:", {k: len(v) for k, v in pairs.items()})

        for group_name, group_info in feature_groups.items():
            cols = group_info["indices"]
            group_dir = args.output / f"seed_{seed}" / group_name
            print(f"\n--- {group_name}: feature indices {cols} ---")

            # Slice features without changing row order, sequence lengths, or pair membership.
            base_group = [seq[:, cols].copy() for seq in base_sequences]
            protected_group = [seq[:, cols].copy() for seq in protected_sequences]

            baseline = run_arm(
                f"{group_name}_baseline", base_group, pairs, args,
                group_dir / "baseline",
            )
            protected = run_arm(
                f"{group_name}_protected", protected_group, pairs, args,
                group_dir / "protected",
            )

            comparison = {
                "seed": seed,
                "feature_group": group_name,
                "feature_indices": cols,
                "feature_description": group_info["description"],
                "input_dimension": len(cols),
                "baseline_dataset": str(args.baseline),
                "protected_dataset": str(args.protected),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "sequence_count": len(index),
                "pair_counts": {k: len(v) for k, v in pairs.items()},
                "baseline": baseline,
                "protected": protected,
                "delta_protected_minus_baseline": {},
            }

            for split in ("validation", "test"):
                comparison["delta_protected_minus_baseline"][split] = {}
                for metric, base_value in baseline["splits"][split].items():
                    protected_value = protected["splits"][split][metric]
                    if isinstance(base_value, (int, float)) and isinstance(protected_value, (int, float)):
                        delta = protected_value - base_value
                        comparison["delta_protected_minus_baseline"][split][metric] = delta
                        summary_rows.append({
                            "seed": seed,
                            "feature_group": group_name,
                            "split": split,
                            "metric": metric,
                            "baseline": base_value,
                            "protected": protected_value,
                            "delta_protected_minus_baseline": delta,
                        })

            group_dir.mkdir(parents=True, exist_ok=True)
            with (group_dir / "comparison.json").open("w") as f:
                json.dump(comparison, f, indent=2)
            run_records.append(comparison)

            print("Test deltas (protected - baseline):")
            for metric, delta in comparison["delta_protected_minus_baseline"]["test"].items():
                print(f"  {metric}: {delta:+.6f}")

    per_seed = pd.DataFrame(summary_rows)
    per_seed.to_csv(args.output / "per_seed_metrics.csv", index=False)

    aggregate_rows = []
    for (group_name, split, metric), group in per_seed.groupby(
        ["feature_group", "split", "metric"], sort=True
    ):
        row = {
            "feature_group": group_name,
            "split": split,
            "metric": metric,
            "n_seeds": int(len(group)),
        }
        for column in ("baseline", "protected", "delta_protected_minus_baseline"):
            values = group[column].astype(float)
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        aggregate_rows.append(row)

    aggregate = pd.DataFrame(aggregate_rows)
    aggregate.to_csv(args.output / "aggregate_metrics.csv", index=False)

    report = {
        "baseline_dataset": str(args.baseline),
        "protected_dataset": str(args.protected),
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "sequence_count": len(index),
        "feature_groups": feature_groups,
        "runs": run_records,
        "aggregate_metrics": aggregate_rows,
        "methodology": (
            "For each seed, pair indices are generated once and reused across all feature groups "
            "and both arms. Each arm is independently trained from the same seed. Feature groups "
            "are full=[0..7], spatial_only=[0,1,7], temporal_only=[2,3,4,5,6]."
        ),
    }
    with (args.output / "ablation_comparison.json").open("w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 16} AGGREGATE TEST RESULTS {'=' * 16}")
    test_rows = aggregate[aggregate["split"] == "test"]
    for row in test_rows.itertuples(index=False):
        if row.metric in ("roc_auc", "average_precision", "f1", "accuracy"):
            print(
                f"{row.feature_group:14s} {row.metric:18s} "
                f"baseline={row.baseline_mean:.6f} ± {row.baseline_std:.6f} | "
                f"protected={row.protected_mean:.6f} ± {row.protected_std:.6f} | "
                f"delta={row.delta_protected_minus_baseline_mean:+.6f} "
                f"± {row.delta_protected_minus_baseline_std:.6f}"
            )
    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
