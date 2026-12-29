
import itertools
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attackers.behavioural.raw_attacker import raw_signature
from attackers.common import ROOT


MIN_LENGTH = 10
TRAIN_SIZES = (200, 500, 1000)
SEEDS = (42, 123, 456)


def build_user_map(frame, split, p1, p2):
    part = frame[frame["split"] == split]
    users = {}

    for row in part.itertuples(index=False):
        users.setdefault(row.unified_user_id, {})[
            row.platform
        ] = row.row_index

    return {
        uid: platforms
        for uid, platforms in users.items()
        if p1 in platforms and p2 in platforms
    }



def make_pairs(users, signatures, p1, p2, seed):
    """Generate balanced positive and negative cross-platform pairs."""

    user_ids = list(users)

    if len(user_ids) < 2:
        raise ValueError("At least two eligible identities are required.")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(user_ids)

    rows = []

    for i, uid in enumerate(shuffled):
        other = shuffled[(i + 1) % len(shuffled)]

        rows.append((
            users[uid][p1],
            users[uid][p2],
            1
        ))

        rows.append((
            users[uid][p1],
            users[other][p2],
            0
        ))

    X = np.vstack([
        np.concatenate([
            np.abs(signatures[a] - signatures[b]),
            signatures[a] * signatures[b]
        ])
        for a, b, _ in rows
    ])

    y = np.array([label for _, _, label in rows])

    return X, y



def main():
    path = ROOT / "data/sequences/xsitetraj_hmm.parquet"
    frame = pd.read_parquet(path).reset_index(drop=True)

    frame = frame[
        frame["sequence_length"] >= MIN_LENGTH
    ].copy().reset_index(drop=True)

    frame["row_index"] = np.arange(len(frame))

    print(f"Sequences: {len(frame)}")

    print("Extracting behavioural signatures...")

    sequences = [
        np.asarray(x, dtype=np.int64)
        for x in frame["observations"]
    ]

    signatures = np.vstack([
        raw_signature(x) for x in sequences
    ])

    print(f"Signature dimensions: {signatures.shape[1]}")

    platform_pairs = list(itertools.combinations(
        sorted(frame["platform"].unique()), 2
    ))

    results = []

    for p1, p2 in platform_pairs:

        print("\n" + "=" * 65)
        print(f"{p1} - {p2}")
        print("=" * 65)

        train_users = build_user_map(
            frame, "train", p1, p2
        )

        test_users = build_user_map(
            frame, "test", p1, p2
        )

        print(
            f"Training identities available: {len(train_users)}"
        )
        print(
            f"Fixed test identities: {len(test_users)}"
        )

        if len(test_users) < 2:
            print("Insufficient test identities. Skipping.")
            continue

        # Fixed test set and fixed test negative pairs
        X_test, y_test = make_pairs(
            test_users, signatures, p1, p2, seed=999
        )

        if len(np.unique(y_test)) < 2:
            continue

        for seed in SEEDS:

            # Nested training samples for a consistent learning curve
            rng = np.random.default_rng(seed)
            shuffled_ids = rng.permutation(
                list(train_users)
            )

            for size in TRAIN_SIZES:

                if len(shuffled_ids) < size:
                    print(
                        f"Skipping {size}: insufficient training identities."
                    )
                    continue

                selected_ids = shuffled_ids[:size]

                selected_users = {
                    uid: train_users[uid]
                    for uid in selected_ids
                }

                X_train, y_train = make_pairs(
                    selected_users, signatures, p1, p2, seed=seed + size
                )

                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed
                    )
                )

                model.fit(X_train, y_train)

                scores = model.predict_proba(X_test)[:, 1]
                predictions = (scores >= 0.5).astype(int)

                result = {
                    "platform_pair": f"{p1}-{p2}",
                    "training_identities": size,
                    "seed": seed,
                    "test_identities": len(test_users),
                    "test_pairs": len(y_test),
                    "accuracy": accuracy_score(
                        y_test, predictions
                    ),
                    "f1": f1_score(
                        y_test, predictions
                    ),
                    "roc_auc": roc_auc_score(
                        y_test, scores
                    )
                }

                results.append(result)

                print(
                    f"Train={size:4d} | Seed={seed} | "
                    f"AUC={result['roc_auc']:.4f} | "
                    f"F1={result['f1']:.4f}"
                )

    if not results:
        raise RuntimeError("No experiments completed.")

    output = pd.DataFrame(results)

    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output.to_csv(
        output_dir / "behavioural_controlled_comparison.csv",
        index=False
    )

    summary = (
        output.groupby(
            ["platform_pair", "training_identities"]
        )
        .agg(
            auc_mean=("roc_auc", "mean"),
            auc_std=("roc_auc", "std"),
            f1_mean=("f1", "mean"),
            accuracy_mean=("accuracy", "mean")
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "behavioural_controlled_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL CONTROLLED COMPARISON")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nResults saved:")
    print(output_dir / "behavioural_controlled_comparison.csv")
    print(output_dir / "behavioural_controlled_summary.csv")


if __name__ == "__main__":
    main()
