#!/usr/bin/env python3
"""MATP-v3: bounded recipient-conditioned temporal gap perturbation.

Replaces v2's platform-wide donor-gap resampling. Each positive inter-event
gap is perturbed relative to itself with bounded multiplicative noise in log
space. Zero gaps are retained. Every sequence duration ratio is guaranteed to
fall within the profile's multiplier bounds (up to floating-point precision).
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
OUTPUT_ROOT = ROOT / "results/protectors/research/temporal/matp_v3"

REQUIRED = {
    "unified_user_id", "platform", "split",
    "sequence_length", "timestamps", "features",
}

PROFILES = {
    "mild": {"log_noise_sigma": 0.08, "min_gap_multiplier": 0.80, "max_gap_multiplier": 1.25, "phase_days": 3.0},
    "moderate": {"log_noise_sigma": 0.16, "min_gap_multiplier": 2.0 / 3.0, "max_gap_multiplier": 1.50, "phase_days": 7.0},
    "strong": {"log_noise_sigma": 0.28, "min_gap_multiplier": 0.50, "max_gap_multiplier": 2.00, "phase_days": 14.0},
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


def perturb_gaps_recipient_conditioned(original_gaps, rng, config):
    """Perturb each positive recipient gap with a hard-bounded multiplier."""
    original = np.asarray(original_gaps, dtype=np.float64)
    protected = original.copy()
    positive = original > 0.0
    if not np.any(positive):
        return protected, {"min_observed_multiplier": 1.0, "max_observed_multiplier": 1.0}

    lower = float(config["min_gap_multiplier"])
    upper = float(config["max_gap_multiplier"])
    if not (0.0 < lower <= 1.0 <= upper):
        raise ValueError(f"Invalid multiplier bounds: [{lower}, {upper}]")

    noise = rng.normal(0.0, float(config["log_noise_sigma"]), size=int(positive.sum()))
    noise = np.clip(noise, np.log(lower), np.log(upper))
    protected[positive] = original[positive] * np.exp(noise)
    observed = protected[positive] / original[positive]
    if np.any(observed < lower - 1e-12) or np.any(observed > upper + 1e-12):
        raise RuntimeError("Recipient-conditioned gap multiplier bound violated")
    return protected, {"min_observed_multiplier": float(observed.min()),
                       "max_observed_multiplier": float(observed.max())}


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


def run_profile(frame, profile_name, seed):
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
        original_ts = parse_timestamps(row["timestamps"], row_id)
        original_features = np.stack([
            np.asarray(step, dtype=np.float32) for step in row["features"]
        ])

        if len(original_ts) != len(original_features):
            raise ValueError(f"Timestamp/feature length mismatch at row {row_id}")

        gaps = gap_seconds(original_ts)
        protected_gaps, gap_diagnostics = perturb_gaps_recipient_conditioned(
            gaps, rng, config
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
        lower = config["min_gap_multiplier"]
        upper = config["max_gap_multiplier"]
        if len(original_ts) > 1 and not (lower - 1e-9 <= utility_row["duration_ratio"] <= upper + 1e-9):
            raise RuntimeError(f"Duration ratio {utility_row['duration_ratio']:.6f} outside [{lower:.6f}, {upper:.6f}] at row {row_id}")
        utility_row["min_gap_multiplier"] = gap_diagnostics["min_observed_multiplier"]
        utility_row["max_gap_multiplier"] = gap_diagnostics["max_observed_multiplier"]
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
        "protector": "MATP-v3-recipient-conditioned-bounded-log-gap",
        "profile": profile_name,
        "seed": seed,
        "source": str(SOURCE),
        "output": str(output_path),
        "configuration": config,
        "fit_protocol": (
            "No donor pools are fitted. Each positive recipient gap is multiplied "
            "by exp(clipped Gaussian noise) in log space. Per-gap multipliers are "
            "hard-bounded by profile limits; zero gaps are retained exactly. "
            "Sequence duration ratios are bounded by the same limits."
        ),
        "sequence_count": int(len(output)),
        "event_count": int(event_count),
        "changed_sequences": int(changed_sequences),
        "max_spatial_feature_delta": float(max_spatial_delta),
        "timestamp_order_violations": int(max_timestamp_order_violation),
        "duration_ratio_hard_bounds": [config["min_gap_multiplier"], config["max_gap_multiplier"]],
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
            "MATP-v3 is an experimental stochastic perturbation heuristic. "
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
    print("Using bounded recipient-conditioned perturbation; no donor pools are fitted.")

    profiles = (
        list(PROFILES)
        if args.profile == "all"
        else [args.profile]
    )

    for profile in profiles:
        run_profile(frame, profile, args.seed)


if __name__ == "__main__":
    main()
