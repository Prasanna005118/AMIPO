
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from attackers.common import ROOT


DEFAULT_DATA_PATH = (
    ROOT
    / "data/behavioural/temporal_fingerprints/"
    / "hashed_identity_matching_demo_20240608_20240615.csv"
)


@dataclass
class TemporalProfile:
    profile_id: int
    identity: object
    platform: str
    timestamps: np.ndarray
    gaps: np.ndarray
    posts: int
    active_days: int


@dataclass
class TemporalFingerprintDataset:
    profiles: list[TemporalProfile]
    summary: dict


def load_temporal_dataset(path=DEFAULT_DATA_PATH):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    frame = pd.read_csv(path)

    required = {
        "creator_name",
        "platform_type",
        "creation_time",
        "label",
    }

    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    frame = frame.drop(
        columns=["Unnamed: 0"],
        errors="ignore",
    )

    if frame[list(required)].isna().any().any():
        raise ValueError("Dataset contains missing required values.")

    frame["creation_time"] = pd.to_datetime(
        frame["creation_time"],
        utc=True,
        errors="raise",
    )

    expected_platforms = {"instagram", "telegram", "twitter"}

    if set(frame["platform_type"].unique()) != expected_platforms:
        raise ValueError("Unexpected or missing platforms.")

    label_counts = (
        frame.groupby(
            ["creator_name", "platform_type"]
        )["label"]
        .nunique()
    )

    if (label_counts != 1).any():
        raise ValueError("Inconsistent identity labels within profiles.")

    frame = frame.sort_values(
        ["platform_type", "creator_name", "creation_time"]
    )

    profiles = []

    for profile_id, ((creator, platform), group) in enumerate(
        frame.groupby(
            ["creator_name", "platform_type"],
            sort=True,
        )
    ):
        timestamps = (
            group["creation_time"]
            .astype("int64")
            .to_numpy(dtype=np.int64)
        )

        if len(timestamps) < 2:
            raise ValueError(
                f"Insufficient events for profile {profile_id}."
            )

        gaps = np.diff(timestamps).astype(np.float64) / 1e9 + 1.0

        if np.any(gaps <= 0) or not np.isfinite(gaps).all():
            raise ValueError("Invalid inter-event gaps.")

        active_days = group["creation_time"].dt.floor("D").nunique()

        profiles.append(
            TemporalProfile(
                profile_id=profile_id,
                identity=group["label"].iloc[0],
                platform=platform,
                timestamps=timestamps,
                gaps=gaps,
                posts=len(group),
                active_days=int(active_days),
            )
        )

    profile_frame = pd.DataFrame([
        {
            "profile_id": p.profile_id,
            "identity": p.identity,
            "platform": p.platform,
            "posts": p.posts,
            "active_days": p.active_days,
        }
        for p in profiles
    ])

    summary = {
        "source": path.name,
        "events": int(len(frame)),
        "profiles": int(len(profiles)),
        "identities": int(profile_frame["identity"].nunique()),
        "platforms": {
            str(k): int(v)
            for k, v in profile_frame["platform"].value_counts().items()
        },
        "profiles_per_identity": {
            str(k): int(v)
            for k, v in (
                profile_frame.groupby("identity")
                .size()
                .value_counts()
                .sort_index()
                .items()
            )
        },
    }

    return TemporalFingerprintDataset(
        profiles=profiles,
        summary=summary,
    )

