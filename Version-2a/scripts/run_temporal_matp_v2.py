#!/usr/bin/env python3
"""
Markovian Activity-Time Perturbation (MATP-v2, regime-conditioned).

Learns platform-level inter-event-gap states and Markov transitions from
TRAIN sequences only. Applies stochastic gap-state perturbation and an
independent trajectory phase shift to every user-platform sequence.

Feature layout:
    0 latitude
    1 longitude
    2 hour_sin
    3 hour_cos
    4 weekday_sin
    5 weekday_cos
    6 log_gap
    7 log_distance

This is an experimental heuristic, not a differential-privacy mechanism.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sequences/xsitetraj_gru.parquet"
OUTPUT_ROOT = ROOT / "results/protectors/research/temporal/matp_v2"

REQUIRED = {
    "unified_user_id", "platform", "split",
    "sequence_length", "timestamps", "features",
}

N_STATES = 8
# Coarse regimes are learned from TRAIN gap quantiles per platform.
REGIME_QUANTILES = np.array([0.0, 0.75, 0.95, 0.99, 1.0])
MAX_REGIME_STEP = 1
EPS = 1e-12

# Higher fidelity preserves original gap states more strongly.
# Higher transition_weight follows platform-level transition patterns more.
PROFILES = {
    "mild": {
        "fidelity": 2.0,
        "transition_weight": 0.35,
        "phase_days": 3.0,
    },
    "moderate": {
        "fidelity": 1.2,
        "transition_weight": 0.70,
        "phase_days": 7.0,
    },
    "strong": {
        "fidelity": 0.7,
        "transition_weight": 1.00,
        "phase_days": 14.0,
    },
}


def parse_timestamps(values, row_id):
    ts = pd.to_datetime(
        list(values),
        utc=True,
        errors="coerce"
    )

    if len(ts) == 0 or ts.isna().any():
        raise ValueError(
            f"Invalid/empty timestamps in sequence row {row_id}"
        )

    # Normalize native datetime resolution before accessing asi8.
    ts = ts.as_unit("ns")

    if len(ts) > 1 and np.any(np.diff(ts.asi8) < 0):
        raise ValueError(
            f"Non-monotonic timestamps in sequence row {row_id}"
        )

    return ts


def gap_seconds(ts):
    ts = ts.as_unit("ns")
    seconds = ts.asi8.astype(np.float64) / 1e9
    gaps = np.diff(seconds, prepend=seconds[0])
    return np.maximum(gaps, 0.0)


def state_ids(log_gaps, edges):
    # edges contains the quantile boundaries; internal boundaries define bins.
    return np.searchsorted(edges[1:-1], log_gaps, side="right").astype(np.int64)


def fit_platform_models(frame):
    """Fit platform-specific coarse gap regimes and regime Markov chains on TRAIN only."""
    train = frame[frame["split"].astype(str).str.lower() == "train"]
    if train.empty:
        raise ValueError("No rows with split='train' found.")

    models = {}
    for platform, part in train.groupby("platform", sort=False):
        sequence_logs = []
        all_logs = []
        for row_id, row in part.iterrows():
            ts = parse_timestamps(row["timestamps"], row_id)
            gaps = gap_seconds(ts)
            if len(gaps) > 1:
                logs = np.log1p(gaps[1:])
                logs = logs[np.isfinite(logs)]
                if len(logs):
                    all_logs.append(logs)
                    sequence_logs.append(logs)

        if not all_logs:
            raise ValueError(f"No usable training gaps for platform {platform!r}")

        pooled = np.concatenate(all_logs)
        regime_edges = np.unique(np.quantile(pooled, REGIME_QUANTILES))
        if len(regime_edges) < 2:
            regime_edges = np.array([pooled.min() - 1e-9, pooled.max() + 1e-9])
        n_regimes = len(regime_edges) - 1
        regime_pools = [[] for _ in range(n_regimes)]
        transitions = np.ones((n_regimes, n_regimes), dtype=np.float64)

        for logs in sequence_logs:
            regimes = np.searchsorted(regime_edges[1:-1], logs, side="right")
            for regime, value in zip(regimes, logs):
                regime_pools[int(regime)].append(float(value))
            for a, b in zip(regimes[:-1], regimes[1:]):
                transitions[int(a), int(b)] += 1.0

        regime_pools = [
            np.asarray(pool if pool else [float(np.median(pooled))], dtype=np.float64)
            for pool in regime_pools
        ]
        transitions /= transitions.sum(axis=1, keepdims=True)
        models[str(platform)] = {
            "regime_edges": regime_edges,
            "regime_pools": regime_pools,
            "transitions": transitions,
            "n_regimes": n_regimes,
            "training_gap_count": int(len(pooled)),
            "training_sequence_count": int(len(part)),
            "regime_quantiles": REGIME_QUANTILES.tolist(),
        }
    return models


def sample_protected_gaps(original_gaps, model, rng, fidelity, transition_weight):
    """Sample within a learned temporal regime, with only local regime transitions."""
    protected = np.asarray(original_gaps, dtype=np.float64).copy()
    if len(protected) <= 1:
        return protected

    logs = np.log1p(np.maximum(protected[1:], 0.0))
    edges = model["regime_edges"]
    original_regimes = np.searchsorted(edges[1:-1], logs, side="right")
    transitions = model["transitions"]
    pools = model["regime_pools"]
    n_regimes = model["n_regimes"]

    previous_regime = None
    new_logs = []
    for original_regime in original_regimes:
        original_regime = int(original_regime)
        if previous_regime is None:
            transition_prior = np.ones(n_regimes, dtype=np.float64)
        else:
            transition_prior = transitions[previous_regime].copy()

        candidates = np.arange(n_regimes)
        # Restrict movement to the same or an adjacent learned regime. This
        # prevents short-gap recipients from receiving multi-year donor gaps.
        allowed = np.abs(candidates - original_regime) <= MAX_REGIME_STEP
        states = candidates[allowed]
        distance = np.abs(states - original_regime) / max(1, n_regimes - 1)
        fidelity_score = np.exp(-fidelity * distance)
        transition_score = np.power(np.maximum(transition_prior[states], EPS), transition_weight)
        probabilities = fidelity_score * transition_score
        probabilities /= probabilities.sum()

        selected_regime = int(rng.choice(states, p=probabilities))
        sampled_log_gap = float(rng.choice(pools[selected_regime]))
        new_logs.append(sampled_log_gap)
        previous_regime = selected_regime

    protected[1:] = np.maximum(np.expm1(np.asarray(new_logs)), 1.0)
    return protected


def rebuild_features(original_features, protected_ts):
    original = np.stack([
        np.asarray(step, dtype=np.float32) for step in original_features
    ]).copy()

    if original.ndim != 2 or original.shape[1] != 8:
        raise ValueError(f"Expected (events, 8) features, got {original.shape}")

    hours = protected_ts.hour.to_numpy(dtype=np.float64)
    weekdays = protected_ts.day_of_week.to_numpy(dtype=np.float64)
    gaps = gap_seconds(protected_ts)

    original[:, 2] = np.sin(2.0 * np.pi * hours / 24.0)
    original[:, 3] = np.cos(2.0 * np.pi * hours / 24.0)
    original[:, 4] = np.sin(2.0 * np.pi * weekdays / 7.0)
    original[:, 5] = np.cos(2.0 * np.pi * weekdays / 7.0)
    original[:, 6] = np.log1p(gaps)

    return original


def distribution(values, bins):
    counts, _ = np.histogram(values, bins=bins)
    probs = counts.astype(np.float64) + 1e-10
    return probs / probs.sum()


def sequence_utility(original_ts, protected_ts):
    original_gaps = gap_seconds(original_ts)[1:]
    protected_gaps = gap_seconds(protected_ts)[1:]

    original_hours = original_ts.hour.to_numpy()
    protected_hours = protected_ts.hour.to_numpy()
    original_weekdays = original_ts.day_of_week.to_numpy()
    protected_weekdays = protected_ts.day_of_week.to_numpy()

    hour_js = float(jensenshannon(
        distribution(original_hours, np.arange(25)),
        distribution(protected_hours, np.arange(25)),
    ))
    weekday_js = float(jensenshannon(
        distribution(original_weekdays, np.arange(8)),
        distribution(protected_weekdays, np.arange(8)),
    ))

    original_duration = (
        (original_ts[-1] - original_ts[0]).total_seconds()
        if len(original_ts) > 1 else 0.0
    )
    protected_duration = (
        (protected_ts[-1] - protected_ts[0]).total_seconds()
        if len(protected_ts) > 1 else 0.0
    )

    return {
        "gap_wasserstein_seconds": float(
            wasserstein_distance(original_gaps, protected_gaps)
        ) if len(original_gaps) and len(protected_gaps) else 0.0,
        "hour_js_divergence": hour_js,
        "weekday_js_divergence": weekday_js,
        "duration_ratio": float(
            protected_duration / original_duration
        ) if original_duration > 0 else 1.0,
    }


def run_profile(frame, models, profile_name, seed):
    config = PROFILES[profile_name]
    rng = np.random.default_rng(seed)

    output = frame.copy(deep=True)
    utility = []
    changed_sequences = 0
    event_count = 0
    max_spatial_delta = 0.0
    max_timestamp_order_violation = 0

    for row_id in range(len(frame)):
        row = frame.iloc[row_id]
        platform = str(row["platform"])
        model = models.get(platform)
        if model is None:
            raise ValueError(f"No fitted training model for platform {platform!r}")

        original_ts = parse_timestamps(row["timestamps"], row_id)
        original_features = np.stack([
            np.asarray(step, dtype=np.float32) for step in row["features"]
        ])

        if len(original_ts) != len(original_features):
            raise ValueError(f"Timestamp/feature length mismatch at row {row_id}")

        gaps = gap_seconds(original_ts)
        protected_gaps = sample_protected_gaps(
            gaps,
            model,
            rng,
            config["fidelity"],
            config["transition_weight"],
        )

        # Independent phase shift per user-platform trajectory.
        phase_limit = int(config["phase_days"] * 86400)
        phase_seconds = int(rng.integers(-phase_limit, phase_limit + 1))

        protected_seconds = (
            original_ts.asi8.astype(np.float64) / 1e9
        )
        protected_seconds[0] += phase_seconds
        for i in range(1, len(protected_seconds)):
            protected_seconds[i] = (
                protected_seconds[i - 1] + protected_gaps[i]
            )

        protected_ns = np.rint(protected_seconds * 1e9).astype(np.int64)
        protected_ts = pd.to_datetime(protected_ns, utc=True)

        if len(protected_ts) > 1:
            violations = int(np.sum(np.diff(protected_ts.asi8) < 0))
            max_timestamp_order_violation = max(
                max_timestamp_order_violation, violations
            )
            if violations:
                raise ValueError(f"Timestamp order violation at row {row_id}")

        protected_features = rebuild_features(
            row["features"], protected_ts
        )

        spatial_delta = float(np.max(np.abs(
            original_features[:, [0, 1, 7]]
            - protected_features[:, [0, 1, 7]]
        )))
        max_spatial_delta = max(max_spatial_delta, spatial_delta)

        if not np.allclose(
            original_features[:, [0, 1, 7]],
            protected_features[:, [0, 1, 7]],
            rtol=0.0,
            atol=0.0,
        ):
            raise ValueError(f"Spatial features changed at row {row_id}")

        if not np.allclose(
            original_features[:, 2:7],
            protected_features[:, 2:7],
            rtol=0.0,
            atol=0.0,
        ):
            changed_sequences += 1

        output.at[output.index[row_id], "timestamps"] = list(protected_ts)
        output.at[output.index[row_id], "features"] = [
            vector.astype(np.float32) for vector in protected_features
        ]

        utility_row = sequence_utility(original_ts, protected_ts)
        utility_row["platform"] = platform
        utility_row["split"] = str(row["split"])
        utility.append(utility_row)
        event_count += len(protected_ts)

    utility_frame = pd.DataFrame(utility)
    output_dir = OUTPUT_ROOT / profile_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "xsitetraj_matp_features.parquet"
    report_path = output_dir / "matp_report.json"

    output.to_parquet(output_path, index=False)

    report = {
        "protector": "MATP-v2-regime-conditioned",
        "profile": profile_name,
        "seed": seed,
        "source": str(SOURCE),
        "output": str(output_path),
        "configuration": config,
        "fit_protocol": (
            "Platform-specific temporal regimes and regime Markov transitions "
            "fit exclusively on split=train sequences; sampling is restricted "
            "to the same or an adjacent learned regime."
        ),
        "sequence_count": int(len(output)),
        "event_count": int(event_count),
        "changed_sequences": int(changed_sequences),
        "max_spatial_feature_delta": float(max_spatial_delta),
        "timestamp_order_violations": int(max_timestamp_order_violation),
        "platform_models": {
            platform: {
                "training_sequences": model["training_sequence_count"],
                "training_gaps": model["training_gap_count"],
                "regimes": model["n_regimes"],
                "regime_edges_log1p_seconds": model["regime_edges"].tolist(),
                "regime_quantiles": model["regime_quantiles"],
            }
            for platform, model in models.items()
        },
        "utility_mean": {
            key: float(value)
            for key, value in utility_frame.mean(numeric_only=True).to_dict().items()
        },
        "utility_median": {
            key: float(value)
            for key, value in utility_frame.median(numeric_only=True).to_dict().items()
        },
        "duration_ratio_diagnostics": {
            "quantiles": {
                str(q): float(utility_frame["duration_ratio"].quantile(q))
                for q in [0.01, 0.25, 0.50, 0.75, 0.95, 0.99]
            },
            "fraction_within_0_5_to_2": float(
                utility_frame["duration_ratio"].between(0.5, 2.0).mean()
            ),
            "fraction_above_10": float(
                (utility_frame["duration_ratio"] > 10.0).mean()
            ),
            "by_platform": {
                str(platform): {
                    "mean": float(group["duration_ratio"].mean()),
                    "median": float(group["duration_ratio"].median()),
                    "q95": float(group["duration_ratio"].quantile(0.95)),
                    "fraction_within_0_5_to_2": float(
                        group["duration_ratio"].between(0.5, 2.0).mean()
                    ),
                    "fraction_above_10": float(
                        (group["duration_ratio"] > 10.0).mean()
                    ),
                }
                for platform, group in utility_frame.groupby("platform")
            },
        },
        "utility_by_split": {
            str(split): {
                key: float(value)
                for key, value in utility_frame.loc[
                    frame["split"].astype(str).str.lower() == str(split).lower()
                ].mean(numeric_only=True).to_dict().items()
            }
            for split in frame["split"].unique()
        },
        "warning": (
            "MATP-v2 is an experimental stochastic perturbation heuristic. "
            "It has no formal differential-privacy guarantee."
        ),
    }

    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nMATP {profile_name.upper()} COMPLETE")
    print("--------------------------------")
    print(f"Sequences:                 {len(output)}")
    print(f"Events:                    {event_count}")
    print(f"Sequences changed:         {changed_sequences}")
    print(f"Max spatial feature delta: {max_spatial_delta:.12f}")
    print(f"Timestamp order violations:{max_timestamp_order_violation}")
    print("Mean utility distortion:")
    for key, value in report["utility_mean"].items():
        print(f"  {key}: {value:.6f}")
    print(f"Output: {output_path}")
    print(f"Report: {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=["mild", "moderate", "strong", "all"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    frame = pd.read_parquet(SOURCE).reset_index(drop=True)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Source is missing columns: {sorted(missing)}")

    if frame.empty:
        raise ValueError("Source sequence dataset is empty.")

    print(f"Loaded {len(frame):,} sequences from {SOURCE}")
    print("Fitting platform models on training split only...")
    models = fit_platform_models(frame)

    profiles = (
        list(PROFILES)
        if args.profile == "all"
        else [args.profile]
    )

    for profile in profiles:
        run_profile(frame, models, profile, args.seed)


if __name__ == "__main__":
    main()
