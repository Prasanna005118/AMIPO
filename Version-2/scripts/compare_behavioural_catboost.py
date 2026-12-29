
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attackers.common import ROOT
from attackers.behavioural.raw_attacker import raw_signature


MIN_LENGTH = 10
TRAIN_SIZES = (200, 500, 1000)
SEEDS = (42, 123, 456)

CATBOOST_ITERATIONS = 800
CATBOOST_DEPTH = 6
CATBOOST_LEARNING_RATE = 0.03
EARLY_STOPPING_ROUNDS = 75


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
    """Create balanced positive and negative cross-platform pairs."""

    user_ids = list(users)

    if len(user_ids) < 2:
        raise ValueError("At least two identities are required.")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(user_ids)

    rows = []

    for i, uid in enumerate(shuffled):
        other = shuffled[(i + 1) % len(shuffled)]

        # Same identity: positive pair
        rows.append((
            users[uid][p1],
            users[uid][p2],
            1
        ))

        # Different identities: negative pair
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


def calculate_metrics(model_name, model, X, y, pair, size, seed):
    scores = model.predict_proba(X)[:, 1]
    predictions = (scores >= 0.5).astype(int)

    return {
        "model": model_name,
        "platform_pair": pair,
        "training_identities": size,
        "seed": seed,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, scores),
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
    print(f"Pair feature dimensions: {signatures.shape[1] * 2}")

    platform_pairs = [
        ("facebook", "foursquare"),
        ("facebook", "twitter"),
        ("foursquare", "twitter"),
    ]

    results = []

    for p1, p2 in platform_pairs:
        pair_name = f"{p1}-{p2}"

        print("\n" + "=" * 70)
        print(pair_name)
        print("=" * 70)

        train_users = build_user_map(
            frame, "train", p1, p2
        )

        validation_users = build_user_map(
            frame, "validation", p1, p2
        )

        test_users = build_user_map(
            frame, "test", p1, p2
        )

        print(f"Training identities: {len(train_users)}")
        print(f"Validation identities: {len(validation_users)}")
        print(f"Test identities: {len(test_users)}")

        if len(train_users) < max(TRAIN_SIZES):
            print("Insufficient training identities. Skipping.")
            continue

        if len(validation_users) < 2 or len(test_users) < 2:
            print("Insufficient validation/test identities. Skipping.")
            continue

        # Fixed validation and test pairs for every experiment
        X_val, y_val = make_pairs(
            validation_users,
            signatures,
            p1,
            p2,
            seed=9001
        )

        X_test, y_test = make_pairs(
            test_users,
            signatures,
            p1,
            p2,
            seed=999
        )

        # Reuse the same training identity ordering for nested
        # learning curves across the three training sizes.
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            shuffled_ids = rng.permutation(
                list(train_users)
            )

            for size in TRAIN_SIZES:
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

                # -----------------------------------------
                # 1. Logistic Regression baseline
                # -----------------------------------------
                lr = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed
                    )
                )

                lr.fit(X_train, y_train)

                lr_result = calculate_metrics(
                    "LogisticRegression",
                    lr,
                    X_test,
                    y_test,
                    pair_name,
                    size,
                    seed
                )

                results.append(lr_result)

                # -----------------------------------------
                # 2. CatBoost
                # -----------------------------------------
                catboost = CatBoostClassifier(
                    iterations=CATBOOST_ITERATIONS,
                    depth=CATBOOST_DEPTH,
                    learning_rate=CATBOOST_LEARNING_RATE,
                    loss_function="Logloss",
                    eval_metric="AUC",
                    l2_leaf_reg=5,
                    random_seed=seed,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=-1
                )

                catboost.fit(
                    X_train,
                    y_train,
                    eval_set=(X_val, y_val),
                    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                    use_best_model=True,
                    verbose=False
                )

                cb_result = calculate_metrics(
                    "CatBoost",
                    catboost,
                    X_test,
                    y_test,
                    pair_name,
                    size,
                    seed
                )

                cb_result["best_iteration"] = (
                    catboost.get_best_iteration()
                )

                results.append(cb_result)

                print(
                    f"Train={size:4d} | Seed={seed} | "
                    f"LR AUC={lr_result['roc_auc']:.4f} | "
                    f"CB AUC={cb_result['roc_auc']:.4f} | "
                    f"CB F1={cb_result['f1']:.4f} | "
                    f"Best iter={cb_result['best_iteration']}"
                )

    if not results:
        raise RuntimeError("No experiments completed.")

    output_dir = ROOT / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "behavioural_catboost_comparison.csv",
        index=False
    )

    summary = (
        results_df.groupby(
            ["platform_pair", "training_identities", "model"]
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
        output_dir / "behavioural_catboost_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("CATBOOST VS LOGISTIC REGRESSION")
    print("=" * 70)

    print(summary.to_string(index=False))

    print("\nSaved:")
    print(output_dir / "behavioural_catboost_comparison.csv")
    print(output_dir / "behavioural_catboost_summary.csv")


if __name__ == "__main__":
    main()

