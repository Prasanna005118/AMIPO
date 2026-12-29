
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attackers.behavioural.raw_attacker import raw_signature
from attackers.common import ROOT, MODELS, save_result


THRESHOLDS = (10, 25, 50, 100)
SEED = 42


def generate_pairs(frame, seed):
    rng = np.random.default_rng(seed)
    pairs = {}

    for split in ("train", "validation", "test"):
        part = frame[frame["split"] == split]

        users = {}

        for row in part.itertuples(index=False):
            users.setdefault(row.unified_user_id, {})[
                row.platform
            ] = row.row_index

        positive = []

        for platforms in users.values():
            names = sorted(platforms)

            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    positive.append((
                        platforms[names[i]],
                        platforms[names[j]],
                        1
                    ))

        negative = []
        user_ids = list(users)

        for uid, platforms in users.items():
            for p1 in platforms:
                for p2 in platforms:
                    if p1 >= p2:
                        continue

                    candidates = [
                        other for other in user_ids
                        if other != uid and p2 in users[other]
                    ]

                    if candidates:
                        other = candidates[
                            int(rng.integers(len(candidates)))
                        ]

                        negative.append((
                            platforms[p1],
                            users[other][p2],
                            0
                        ))

        rng.shuffle(negative)

        split_pairs = positive + negative[:len(positive)]
        rng.shuffle(split_pairs)

        pairs[split] = split_pairs

        print(
            f"  {split}: identities={len(users)}, "
            f"positive={len(positive)}, "
            f"negative={min(len(negative), len(positive))}, "
            f"total={len(split_pairs)}"
        )

    return pairs


def build_pair_features(rows, signatures):
    if not rows:
        raise ValueError("No pairs generated.")

    return np.vstack([
        np.concatenate([
            np.abs(signatures[a] - signatures[b]),
            signatures[a] * signatures[b]
        ])
        for a, b, _ in rows
    ])


def run_experiment(original, threshold):

    print("\n" + "=" * 65)
    print(f"MINIMUM SEQUENCE LENGTH: {threshold}")
    print("=" * 65)

    # Filter sequences using their actual observation lengths
    frame = original[
        original["sequence_length"] >= threshold
    ].copy().reset_index(drop=True)

    frame["row_index"] = np.arange(len(frame))

    if frame.empty:
        print("No sequences remain. Skipping.")
        return

    print(f"Remaining sequences: {len(frame)}")
    print(f"Unique identities: {frame.unified_user_id.nunique()}")

    print("\nSequences by split:")
    print(frame.groupby("split").size().to_string())

    print("\nSequences by platform:")
    print(frame.groupby("platform").size().to_string())

    # Extract signatures
    sequences = [
        np.asarray(x, dtype=np.int64)
        for x in frame["observations"]
    ]

    signatures = np.vstack([
        raw_signature(x) for x in sequences
    ])

    print(f"\nSignature dimensions: {signatures.shape[1]}")

    # Regenerate pairs after filtering
    pairs = generate_pairs(frame, SEED)

    X_train = build_pair_features(
        pairs["train"], signatures
    )

    y_train = np.array([
        label for _, _, label in pairs["train"]
    ])

    if len(np.unique(y_train)) < 2:
        print("Insufficient training classes. Skipping.")
        return

    # Train classifier
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        )
    )

    model.fit(X_train, y_train)

    experiment_name = f"behavioural_raw_minlen_{threshold}"

    # Save model independently
    joblib.dump(
        {
            "classifier": model,
            "minimum_sequence_length": threshold,
            "signature_dimensions": signatures.shape[1],
            "training_pair_count": len(y_train)
        },
        MODELS / f"{experiment_name}.joblib"
    )

    # Evaluate validation and test
    for split in ("validation", "test"):

        rows = pairs[split]

        if not rows:
            print(f"{split}: no pairs available. Skipping.")
            continue

        X_split = build_pair_features(rows, signatures)

        y_split = np.array([
            label for _, _, label in rows
        ])

        scores = model.predict_proba(X_split)[:, 1]
        predictions = (scores >= 0.5).astype(int)

        save_result(
            experiment_name,
            split,
            y_split,
            predictions,
            scores
        )


def main():

    path = ROOT / "data/sequences/xsitetraj_hmm.parquet"
    original = pd.read_parquet(path)

    required = {
        "unified_user_id",
        "platform",
        "split",
        "sequence_length",
        "observations"
    }

    if not required <= set(original.columns):
        raise ValueError("Unexpected HMM sequence schema.")

    print("Original dataset:")
    print(f"Sequences: {len(original)}")
    print(f"Identities: {original.unified_user_id.nunique()}")
    print(
        "Sequence length statistics:\n",
        original.sequence_length.describe().to_string()
    )

    for threshold in THRESHOLDS:
        run_experiment(original, threshold)


if __name__ == "__main__":
    main()

