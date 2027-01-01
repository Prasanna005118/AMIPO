#!/usr/bin/env python3
"""
Markovian Activity-Time Perturbation (MATP).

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
OUTPUT_ROOT = ROOT / "results/protectors/research/temporal/matp"

REQUIRED = {
    "unified_user_id", "platform", "split",
    "sequence_length", "timestamps", "features",
}

N_STATES = 8
EPS = 1e-12

# Higher fidelity preserves original gap states more strongly.
# Higher transition_weight follows platform-level transition patterns more.
PROFILES = {
    "mild": {
        "fidelity": 2.0,
        "transition_weight": 0.35,
        "phase_days": 3,
        "phase_hours": 1,
    },
    "moderate": {
        "fidelity": 1.2,
        "transition_weight": 0.70,
        "phase_days": 7,
        "phase_hours": 3,
    },
    "strong": {
        "fidelity": 0.7,
        "transition_weight": 1.00,
        "phase_days": 14,
        "phase_hours": 6,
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
    """Fit quantile bins, gap pools and Markov transitions from train only."""
    train = frame[frame["split"].astype(str).str.lower() == "train"]
    if train.empty:
        raise ValueError("No rows with split='train' found.")

    models = {}

    for platform, part in train.groupby("platform", sort=False):
        all_logs = []
        sequence_logs = []

        for row_id, row in part.iterrows():
            ts = parse_timestamps(row["timestamps"], row_id)
            gaps = gap_seconds(ts)

            # Exclude the first zero gap from fitting.
            if len(gaps) > 1:
                logs = np.log1p(gaps[1:])
                logs = logs[np.isfinite(logs)]
                if len(logs):
                    all_logs.append(logs)
                    sequence_logs.append(logs)

        if not all_logs:
            raise ValueError(f"No usable training gaps for platform {platform!r}")

        pooled = np.concatenate(all_logs)
        quantiles = np.linspace(0.0, 1.0, N_STATES + 1)
        edges = np.quantile(pooled, quantiles)
        edges = np.unique(edges)

        if len(edges) < 2:
            # Degenerate platform: all gaps effectively identical.
            edges = np.array([pooled.min() - 1e-9, pooled.max() + 1e-9])

        n_states = len(edges) - 1
        pools = [[] for _ in range(n_states)]
        transitions = np.ones((n_states, n_states), dtype=np.float64)

        for logs in sequence_logs:
            states = state_ids(logs, edges)
            for s, value in zip(states, logs):
                pools[int(s)].append(float(value))
            for a, b in zip(states[:-1], states[1:]):
                transitions[int(a), int(b)] += 1.0

        pools = [
            np.asarray(pool if pool else [float(np.median(pooled))], dtype=np.float64)
            for pool in pools
        ]
        transitions /= transitions.sum(axis=1, keepdims=True)

        models[str(platform)] = {
            "edges": edges,
            "pools": pools,
            "transitions": transitions,
            "n_states": n_states,
            "training_gap_count": int(len(pooled)),
            "training_sequence_count": int(len(part)),
        }

    return models


def sample_protected_gaps(
    original_gaps,
    model,
    rng,
    fidelity,
    transition_weight,
):
    protected = np.asarray(original_gaps, dtype=np.float64).copy()
    if len(protected) <= 1:
        return protected

    logs = np.log1p(np.maximum(protected[1:], 0.0))
    original_states = state_ids(logs, model["edges"])
    transitions = model["transitions"]
    pools = model["pools"]

    previous_protected_state = None
    new_logs = []

    for original_state in original_states:
        original_state = int(original_state)

        # First gap-state choice is based on original state.
        if previous_protected_state is None:
            transition_prior = np.ones(model["n_states"], dtype=np.float64)
        else:
            transition_prior = transitions[previous_protected_state].copy()

        states = np.arange(model["n_states"], dtype=np.float64)

        # State distance is normalized so the fidelity parameter behaves
        # consistently across platforms with different numbers of bins.
        distance = np.abs(states - original_state) / max(
            1.0, model["n_states"] - 1
        )
        fidelity_score = np.exp(-fidelity * distance)

        # Transition probabilities are smoothed during fitting.
        transition_score = np.power(
            np.maximum(transition_prior, EPS),
            transition_weight,
        )

        probabilities = fidelity_score * transition_score
        probabilities /= probabilities.sum()

        selected_state = int(rng.choice(model["n_states"], p=probabilities))
        sampled_log_gap = float(rng.choice(pools[selected_state]))

        new_logs.append(sampled_log_gap)
        previous_protected_state = selected_state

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

        # Independent integer-day and intraday phase components.
        # Whole-day shifts preserve hour-of-day exactly.
        # Hour shifts alter hour-of-day and may cross a weekday boundary.
        day_offset = int(rng.integers(
            -config["phase_days"], config["phase_days"] + 1
        ))
        hour_limit_seconds = int(config["phase_hours"] * 3600)
        hour_offset_seconds = int(rng.integers(
            -hour_limit_seconds, hour_limit_seconds + 1
        ))
        phase_seconds = day_offset * 86400 + hour_offset_seconds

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

        utility.append(sequence_utility(original_ts, protected_ts))
        event_count += len(protected_ts)

    utility_frame = pd.DataFrame(utility)
    output_dir = OUTPUT_ROOT / profile_name
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "xsitetraj_matp_features.parquet"
    report_path = output_dir / "matp_report.json"

    output.to_parquet(output_path, index=False)

    report = {
        "protector": "MATP",
        "profile": profile_name,
        "seed": seed,
        "source": str(SOURCE),
        "output": str(output_path),
        "configuration": config,
        "fit_protocol": (
            "Platform-specific quantile gap states and Markov transitions "
            "fit exclusively on split=train sequences."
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
                "states": model["n_states"],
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
            "MATP is an experimental stochastic perturbation heuristic. "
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
