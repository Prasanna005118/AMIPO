import numpy as np
import pandas as pd


def extract_profile_features(profile):
    gaps = np.asarray(profile.gaps, dtype=np.float64)

    if len(gaps) == 0:
        raise ValueError("Profile has no inter-event gaps.")

    log_gaps = np.log1p(gaps)

    mean_gap = float(np.mean(gaps))
    std_gap = float(np.std(gaps))

    burstiness = (
        (std_gap - mean_gap) / (std_gap + mean_gap)
        if std_gap + mean_gap > 0
        else 0.0
    )

    quantiles = np.quantile(
        log_gaps,
        [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0],
    )

    histogram, _ = np.histogram(
        log_gaps,
        bins=20,
        range=(0.0, np.log1p(7 * 24 * 3600)),
    )

    histogram = histogram.astype(np.float64)
    histogram /= max(histogram.sum(), 1.0)

    return np.concatenate([
        quantiles,
        histogram,
        np.array([
            np.log1p(profile.posts),
            np.log1p(profile.active_days),
            np.log1p(mean_gap),
            np.log1p(std_gap),
            burstiness,
            len(np.unique(log_gaps)) / len(log_gaps),
        ]),
    ]).astype(np.float32)


def build_feature_matrix(dataset):
    records = []
    features = []

    for profile in dataset.profiles:
        features.append(extract_profile_features(profile))

        records.append({
            "profile_id": profile.profile_id,
            "identity": profile.identity,
            "platform": profile.platform,
        })

    matrix = np.vstack(features)
    metadata = pd.DataFrame(records)

    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite temporal features found.")

    return matrix, metadata
