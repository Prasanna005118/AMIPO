
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attackers.common import ROOT, MODELS, save_result


def raw_signature(observations):
    obs = np.asarray(observations, dtype=np.int64)

    if obs.ndim != 1 or len(obs) == 0:
        raise ValueError("Invalid behavioural sequence.")

    if np.any((obs < 0) | (obs >= 64)):
        raise ValueError("Observations must be in [0, 63].")

    # Joint symbol frequencies
    symbol_freq = np.bincount(
        obs, minlength=64
    ).astype(np.float64)

    symbol_freq /= max(symbol_freq.sum(), 1)

    # Decode hour, gap and distance bins
    components = [
        obs // 16,
        (obs // 4) % 4,
        obs % 4
    ]

    # Component transition distributions
    component_transitions = []

    for values in components:
        counts = np.zeros((4, 4), dtype=np.float64)

        if len(values) > 1:
            np.add.at(counts, (values[:-1], values[1:]), 1)
            counts /= max(counts.sum(), 1)

        component_transitions.append(counts.ravel())

    # Sequence statistics
    nonzero = symbol_freq > 0

    entropy = -np.sum(
        symbol_freq[nonzero] * np.log(symbol_freq[nonzero])
    ) / np.log(64)

    unique_ratio = np.count_nonzero(symbol_freq) / 64

    run_lengths = np.diff(
        np.r_[
            0,
            np.flatnonzero(np.diff(obs) != 0) + 1,
            len(obs)
        ]
    )

    mean_run = np.mean(run_lengths) / len(obs)

    transition_rate = (
        np.mean(obs[1:] != obs[:-1])
        if len(obs) > 1 else 0.0
    )

    statistics = np.array([
        entropy,
        unique_ratio,
        mean_run,
        transition_rate
    ])

    return np.concatenate([
        symbol_freq,
        *component_transitions,
        statistics
    ]).astype(np.float32)


class RawBehaviouralAttacker:

    def __init__(self, seed=42):
        self.seed = seed

    def run(self):

        frame = pd.read_parquet(
            ROOT / "data/sequences/xsitetraj_hmm.parquet"
        ).reset_index(drop=True)

        required = {
            "unified_user_id",
            "platform",
            "split",
            "observations"
        }

        if not required <= set(frame.columns):
            raise ValueError("Unexpected sequence schema.")

        sequences = [
            np.asarray(x, dtype=np.int64)
            for x in frame["observations"]
        ]

        signatures = np.vstack([
            raw_signature(x) for x in sequences
        ])

        print(f"Raw signature dimensions: {signatures.shape[1]}")

        index = {
            (r.unified_user_id, r.platform): i
            for i, r in enumerate(frame.itertuples(index=False))
        }

        rng = np.random.default_rng(self.seed)
        pairs = {}

        for split in ("train", "validation", "test"):

            part = frame[frame.split == split]
            users = {}

            for r in part.itertuples(index=False):
                users.setdefault(r.unified_user_id, {})[
                    r.platform
                ] = index[(r.unified_user_id, r.platform)]

            # Positive pairs: same identity, different platforms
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

            # Negative pairs: different identities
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
                f"{split}: {len(positive)} positive, "
                f"{min(len(negative), len(positive))} negative"
            )

        def pair_features(rows):
            if not rows:
                raise ValueError("No pairs generated.")

            return np.vstack([
                np.concatenate([
                    np.abs(signatures[a] - signatures[b]),
                    signatures[a] * signatures[b]
                ])
                for a, b, _ in rows
            ])

        X_train = pair_features(pairs["train"])
        y_train = np.array([
            y for _, _, y in pairs["train"]
        ])

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.seed
            )
        )

        model.fit(X_train, y_train)

        joblib.dump(
            {
                "classifier": model,
                "signature_dimensions": signatures.shape[1]
            },
            MODELS / "behavioural_raw.joblib"
        )

        for split in ("validation", "test"):

            rows = pairs[split]
            X_split = pair_features(rows)

            y_split = np.array([
                y for _, _, y in rows
            ])

            scores = model.predict_proba(X_split)[:, 1]

            save_result(
                "behavioural_raw",
                split,
                y_split,
                (scores >= 0.5).astype(int),
                scores
            )

