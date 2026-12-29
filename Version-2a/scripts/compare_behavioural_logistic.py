
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attackers.common import ROOT
from attackers.behavioural.raw_attacker import raw_signature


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
    user_ids = list(users)

    if len(user_ids) < 2:
        raise ValueError("At least two identities required.")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(user_ids)

    rows = []

    for i, uid in enumerate(shuffled):
        other = shuffled[(i + 1) % len(shuffled)]

        rows.append((users[uid][p1], users[uid][p2], 1))
        rows.append((users[uid][p1], users[other][p2], 0))

    X = np.vstack([
        np.concatenate([
            np.abs(signatures[a] - signatures[b]),
            signatures[a] * signatures[b]
        ])
        for a, b, _ in rows
    ])

    y = np.array([label for _, _, label in rows])

    return X, y


def evaluate(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
    }


def main():
    path = ROOT / "data/sequences/xsitetraj_hmm.parquet"

    frame = pd.read_parquet(path).reset_index(drop=True)

    frame = frame[
        frame["sequence_length"] >= MIN_LENGTH
    ].copy().reset_index(drop=True)

    frame["row_index"] = np.arange(len(frame))

    print(f"Sequences: {len(frame)}")
    print("Extracting behavioural signatures...")

    signatures = np.vstack([
        raw_signature(np.asarray(obs, dtype=np.int64))
        for obs in frame["observations"]
    ])

    print(f"Signature dimensions: {signatures.shape[1]}")

    platform_pairs = [
        ("facebook", "foursquare"),
        ("facebook", "twitter"),
        ("foursquare", "twitter"),
    ]

    results = []

    for p1, p2 in platform_pairs:
        pair_name = f"{p1}-{p2}"

        print("\n" + "=" * 65)
        print(pair_name)
        print("=" * 65)

        train_users = build_user_map(
            frame, "train", p1, p2
        )

        test_users = build_user_map(
            frame, "test", p1, p2
        )

        print(f"Training identities: {len(train_users)}")
        print(f"Test identities: {len(test_users)}")

        X_test, y_test = make_pairs(
            test_users, signatures, p1, p2, seed=999
        )

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            shuffled_ids = rng.permutation(list(train_users))

            for size in TRAIN_SIZES:
                if len(shuffled_ids) < size:
                    continue

                selected_users = {
                    uid: train_users[uid]
                    for uid in shuffled_ids[:size]
                }

                X_train, y_train = make_pairs(
                    selected_users,
                    signatures,
                    p1,
                    p2,
                    seed=seed + size
                )

                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=2000,
                        solver="lbfgs",
                        class_weight="balanced",
                        random_state=seed
                    )
                )

                model.fit(X_train, y_train)

                metrics = evaluate(model, X_test, y_test)

                result = {
                    "platform_pair": pair_name,
                    "training_identities": size,
                    "seed": seed,
                    "test_identities": len(test_users),
                    **metrics
                }

                results.append(result)

                print(
                    f"Train={size:4d} | Seed={seed} | "
                    f"AUC={metrics['roc_auc']:.4f} | "
                    f"F1={metrics['f1']:.4f} | "
                    f"Accuracy={metrics['accuracy']:.4f}"
                )

    if not results:
        raise RuntimeError("No experiments completed.")

    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "behavioural_logistic_comparison.csv",
        index=False
    )

    summary = (
        results_df.groupby(
            ["platform_pair", "training_identities"]
        )
        .agg(
            auc_mean=("roc_auc", "mean"),
            auc_std=("roc_auc", "std"),
            f1_mean=("f1", "mean"),
            accuracy_mean=("accuracy", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "behavioural_logistic_summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("LOGISTIC REGRESSION RESULTS")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nResults saved:")
    print(output_dir / "behavioural_logistic_comparison.csv")
    print(output_dir / "behavioural_logistic_summary.csv")


if __name__ == "__main__":
    main()

