
from pathlib import Path

import numpy as np
import pandas as pd
from data.dataset_registry import DATA_ROOT


RRECORDS_PATH = (
    DATA_ROOT / "source/RealWorldData/processed/records/"
    "xsitetraj_records.parquet"
)
PAIRS_PATH = DATA_ROOT / "cross_platform/xsitetraj_pairs.parquet"
OUTPUT_DIR = DATA_ROOT / "sequences"

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized distance between consecutive coordinates."""
    lat1, lon1, lat2, lon2 = map(
        np.radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    return 2 * EARTH_RADIUS_KM * np.arcsin(
        np.sqrt(np.clip(a, 0, 1))
    )


def build_split_mapping(pairs):
    required = {"identity_a", "identity_b", "split"}
    missing = required - set(pairs.columns)

    if missing:
        raise ValueError(f"Missing pair columns: {sorted(missing)}")

    mapping = pd.concat(
        [
            pairs[["identity_a", "split"]].rename(
                columns={"identity_a": "unified_user_id"}
            ),
            pairs[["identity_b", "split"]].rename(
                columns={"identity_b": "unified_user_id"}
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()

    conflicts = mapping.groupby("unified_user_id")["split"].nunique()
    if (conflicts > 1).any():
        raise ValueError("An identity appears in multiple splits.")

    return mapping


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading source records and pair splits...")
    records = pd.read_parquet(RECORDS_PATH)
    pairs = pd.read_parquet(PAIRS_PATH)

    required = {
        "record_id",
        "unified_user_id",
        "platform",
        "timestamp",
        "latitude",
        "longitude",
    }

    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing record columns: {sorted(missing)}")

    records["timestamp"] = pd.to_datetime(
        records["timestamp"], errors="raise"
    )

    mapping = build_split_mapping(pairs)

    records = records.merge(
        mapping,
        on="unified_user_id",
        how="left",
        validate="many_to_one",
    )

    unassigned = records["split"].isna().sum()
    print(f"Unassigned records excluded: {unassigned:,}")

    records = records.dropna(subset=["split"]).copy()

    records = records.sort_values(
        ["unified_user_id", "platform", "timestamp", "record_id"]
    ).reset_index(drop=True)

    # Flag suspicious dates. These are retained, not removed.
    platform = records["platform"].str.lower()
    year = records["timestamp"].dt.year

    records["timestamp_flag"] = (
        ((platform == "facebook") & (year < 2010))
        | ((platform == "foursquare") & (year == 2008))
    )

    flagged = int(records["timestamp_flag"].sum())
    print(f"Flagged timestamp events: {flagged:,}")

    # Derive event-level temporal and movement features.
    records["hour"] = records["timestamp"].dt.hour
    records["weekday"] = records["timestamp"].dt.dayofweek

    grouped = records.groupby(
        ["unified_user_id", "platform"], sort=False
    )

    records["gap_seconds"] = (
        grouped["timestamp"]
        .diff()
        .dt.total_seconds()
        .fillna(0)
        .clip(lower=0)
    )

    previous_lat = grouped["latitude"].shift()
    previous_lon = grouped["longitude"].shift()

    records["distance_km"] = haversine_km(
        previous_lat.fillna(records["latitude"]),
        previous_lon.fillna(records["longitude"]),
        records["latitude"],
        records["longitude"],
    )

    # GRU: continuous event-level features.
    records["hour_sin"] = np.sin(
        2 * np.pi * records["hour"] / 24
    )
    records["hour_cos"] = np.cos(
        2 * np.pi * records["hour"] / 24
    )
    records["weekday_sin"] = np.sin(
        2 * np.pi * records["weekday"] / 7
    )
    records["weekday_cos"] = np.cos(
        2 * np.pi * records["weekday"] / 7
    )

    records["log_gap"] = np.log1p(records["gap_seconds"])
    records["log_distance"] = np.log1p(records["distance_km"])

    gru_columns = [
        "latitude",
        "longitude",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "log_gap",
        "log_distance",
    ]

    # HMM: three categorical observations, four bins each.
    # Quantile boundaries are fitted exclusively on training events.
    train = records["split"].eq("train")

    def training_quantile_edges(column):
        values = records.loc[train, column].to_numpy()
        edges = np.quantile(values, [0.25, 0.50, 0.75])
        return np.unique(edges)

    gap_edges = training_quantile_edges("gap_seconds")
    distance_edges = training_quantile_edges("distance_km")

    records["hour_bin"] = records["hour"] // 6
    records["gap_bin"] = np.digitize(
        records["gap_seconds"], gap_edges
    )
    records["distance_bin"] = np.digitize(
        records["distance_km"], distance_edges
    )

    # 4 × 4 × 4 = 64 possible discrete observations.
    records["hmm_state"] = (
        records["hour_bin"] * 16
        + records["gap_bin"] * 4
        + records["distance_bin"]
    ).astype("int8")

    # One row per identity-platform sequence.
    gru_rows = []
    hmm_rows = []

    print("Building sequences...")

    for (identity, platform_name), group in records.groupby(
        ["unified_user_id", "platform"], sort=False
    ):
        group = group.sort_values("timestamp")

        metadata = {
            "unified_user_id": identity,
            "platform": platform_name,
            "split": group["split"].iloc[0],
            "sequence_length": len(group),
            "record_ids": group["record_id"].tolist(),
            "timestamps": group["timestamp"].tolist(),
            "timestamp_flags": group["timestamp_flag"].tolist(),
        }

        gru_rows.append({
            **metadata,
            "features": group[gru_columns].to_numpy(
                dtype=np.float32
            ).tolist(),
        })

        hmm_rows.append({
            **metadata,
            "observations": group["hmm_state"].tolist(),
        })

    gru = pd.DataFrame(gru_rows)
    hmm = pd.DataFrame(hmm_rows)

    gru_path = OUTPUT_DIR / "xsitetraj_gru.parquet"
    hmm_path = OUTPUT_DIR / "xsitetraj_hmm.parquet"

    gru.to_parquet(gru_path, index=False)
    hmm.to_parquet(hmm_path, index=False)

    print("\nSequence preparation complete.")
    print(f"GRU: {gru_path}")
    print(f"HMM: {hmm_path}")

    print("\nSequence counts by split:")
    print(gru.groupby("split").size().to_string())

    print("\nSequence length statistics:")
    print(gru["sequence_length"].describe().to_string())

    print("\nTimestamp flags:")
    print(
        f"Flagged sequences: "
        f"{sum(any(flags) for flags in gru['timestamp_flags'])}"
    )
    print(f"Flagged events: {flagged:,}")

    print("\nOutput shapes:")
    print(f"GRU: {len(gru):,} sequences, 8 features/event")
    print(f"HMM: {len(hmm):,} sequences, 64 possible states")


if __name__ == "__main__":
    main()
