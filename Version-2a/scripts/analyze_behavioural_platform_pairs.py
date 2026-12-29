
import itertools
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attackers.behavioural.raw_attacker import raw_signature
from attackers.common import ROOT, MODELS, save_result


MIN_LENGTH = 10
SEED = 42


def generate_platform_pairs(frame, p1, p2, seed):
    rng = np.random.default_rng(seed)
    pairs = {}

    for split in ("train", "validation", "test"):
        part = frame[frame["split"] == split]

        # Keep only identities with both required platforms
        users = {}

        for row in part.itertuples(index=False):
            users.setdefault(row.unified_user_id, {})[
                row.platform
            ] = row.row_index

        eligible = {
            uid: platforms
            for uid, platforms in users.items()
            if p1 in platforms and p2 in platforms
        }

        user_ids = list(eligible)

        positive = [
            (platforms[p1], platforms[p2], 1)
            for platforms in eligible.values()
        ]

        negative = []

        # Each negative compares the same platform combination,
        # but across two different identities.
        for uid in user_ids:
            candidates = [
                other for other in user_ids
                if other != uid
            ]

            if not candidates:
                continue

            other = candidates[
                int(rng.integers(len(candidates)))
            ]

            negative.append((
                eligible[uid][p1],
                eligible[other][p2],
                0
            ))

        rng.shuffle(negative)

        # Keep balanced classes
        count = min(len(positive), len(negative))
        split_pairs = positive[:count] + negative[:count]

        rng.shuffle(split_pairs)
        pairs[split] = split_pairs

        print(
            f"  {split}: eligible identities={len(eligible)}, "
            f"positive={count}, negative={count}, "
            f"total={len(split_pairs)}"
        )

    return pairs


def pair_features(rows, signatures):
    if not rows:
        return np.empty((0, signatures.shape[1] * 2))

    return np.vstack([
        np.concatenate([
            np.abs(signatures[a] - signatures[b]),
            signatures[a] * signatures[b]
        ])
        for a, b, _ in rows
    ])


def run_platform_pair(frame, signatures, p1, p2):
    name = f"behavioural_raw_{p1}_{p2}_minlen_{MIN_LENGTH}"

    print("\n" + "=" * 65)
    print(f"PLATFORM PAIR: {p1} - {p2}")
    print("=" * 65)

    pairs = generate_platform_pairs(
        frame, p1, p2, SEED
    )

    train_rows = pairs["train"]

    if len(train_rows) < 4:
        print("Insufficient training pairs. Skipping.")
        return

    X_train = pair_features(train_rows, signatures)
    y_train = np.array([label for _, _, label in train_rows])

    if len(np.unique(y_train)) < 2:
        print("Training data contains only one class. Skipping.")
        return

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        )
    )

    model.fit(X_train, y_train)

    joblib.dump(
        {
            "classifier": model,
            "platform_pair": (p1, p2),
            "minimum_sequence_length": MIN_LENGTH,
            "signature_dimensions": signatures.shape[1]
        },
        MODELS / f"{name}.joblib"
    )

    for split in ("validation", "test"):
        rows = pairs[split]

        if len(rows) < 2:
            print(f"{split}: insufficient pairs. Skipping.")
            continue

        X_split = pair_features(rows, signatures)
        y_split = np.array([label for _, _, label in rows])

        scores = model.predict_proba(X_split)[:, 1]
        predictions = (scores >= 0.5).astype(int)

        save_result(
            name,
            split,
            y_split,
            predictions,
            scores
        )


def main():
    path = ROOT / "data/sequences/xsitetraj_hmm.parquet"
    frame = pd.read_parquet(path).reset_index(drop=True)

    required = {
        "unified_user_id",
        "platform",
        "split",
        "sequence_length",
        "observations"
    }

    if not required <= set(frame.columns):
        raise ValueError("Unexpected sequence schema.")

    frame = frame[
        frame["sequence_length"] >= MIN_LENGTH
    ].copy().reset_index(drop=True)

    frame["row_index"] = np.arange(len(frame))

    print(f"Minimum sequence length: {MIN_LENGTH}")
    print(f"Remaining sequences: {len(frame)}")

    sequences = [
        np.asarray(x, dtype=np.int64)
        for x in frame["observations"]
    ]

    signatures = np.vstack([
        raw_signature(x) for x in sequences
    ])

    print(f"Signature dimensions: {signatures.shape[1]}")

    platforms = sorted(frame["platform"].unique())

    for p1, p2 in itertools.combinations(platforms, 2):
        run_platform_pair(
            frame, signatures, p1, p2
        )


if __name__ == "__main__":
    main()

