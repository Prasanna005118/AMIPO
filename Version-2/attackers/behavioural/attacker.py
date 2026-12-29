
import joblib
import numpy as np
import pandas as pd

from hmmlearn.hmm import CategoricalHMM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from attackers.common import ROOT, MODELS, save_result


def enriched_signature(model, observations):
    """Build an identity signature using HMM and observed behaviour."""

    obs = np.asarray(observations, dtype=np.int64)

    if obs.ndim != 1 or len(obs) == 0:
        raise ValueError("Observations must be a non-empty 1D sequence.")

    if np.any((obs < 0) | (obs >= 64)):
        raise ValueError("HMM observations must be integers in [0, 63].")

    # 1. HMM posterior occupancy and expected transitions
    posterior = model.predict_proba(obs.reshape(-1, 1))
    n = model.n_components

    occupancy = posterior.mean(axis=0)

    hmm_transitions = np.zeros((n, n), dtype=np.float64)

    if len(posterior) > 1:
        hmm_transitions = posterior[:-1].T @ posterior[1:]
        hmm_transitions /= max(hmm_transitions.sum(), 1e-12)

    hmm_features = np.concatenate([
        occupancy,
        hmm_transitions.ravel()
    ])

    # 2. Frequency distribution of the 64 joint behavioural symbols
    symbol_freq = np.bincount(obs, minlength=64).astype(np.float64)
    symbol_freq /= max(symbol_freq.sum(), 1)

    # Decode hour, gap and distance bins
    components = [
        obs // 16,
        (obs // 4) % 4,
        obs % 4
    ]

    # 3. Transition distributions for each component
    component_transitions = []

    for values in components:
        counts = np.zeros((4, 4), dtype=np.float64)

        if len(values) > 1:
            np.add.at(counts, (values[:-1], values[1:]), 1)
            counts /= max(counts.sum(), 1)

        component_transitions.append(counts.ravel())

    # 4. Sequence-level statistics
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
        hmm_features,
        symbol_freq,
        *component_transitions,
        statistics
    ]).astype(np.float32)


class BehaviouralAttacker:
    """Population HMM with enriched behavioural identity signatures."""

    def __init__(self, states=8, iterations=30, seed=42, n_init=5):
        self.states = states
        self.iterations = iterations
        self.seed = seed
        self.n_init = n_init

    def run(self):
        frame = pd.read_parquet(
            ROOT / "data/sequences/xsitetraj_hmm.parquet"
        )

        required = {
            "unified_user_id",
            "platform",
            "split",
            "observations"
        }

        if not required <= set(frame.columns):
            raise ValueError("Unexpected HMM sequence schema.")

        frame = frame.reset_index(drop=True)

        sequences = [
            np.asarray(x, dtype=np.int64)
            for x in frame["observations"]
        ]

        if any(len(x) == 0 for x in sequences):
            raise ValueError("Empty sequences found in HMM dataset.")

        train_idx = np.flatnonzero(
            frame["split"].to_numpy() == "train"
        )

        if len(train_idx) == 0:
            raise ValueError("No training sequences found.")

        # Fit on a bounded, deterministic training subset
        rng = np.random.default_rng(self.seed)

        chosen = rng.choice(
            train_idx,
            min(len(train_idx), 5000),
            replace=False
        )

        train_seqs = [sequences[i] for i in chosen]
        lengths = [len(x) for x in train_seqs]

        X = np.concatenate([
            x.reshape(-1, 1) for x in train_seqs
        ], axis=0)

        # Multiple initializations to reduce local-optimum sensitivity
        best_hmm = None
        best_score = -np.inf

        for attempt in range(self.n_init):
            candidate = CategoricalHMM(
                n_components=self.states,
                n_iter=self.iterations,
                random_state=self.seed + attempt,
                verbose=False,
                init_params="ste",
                params="ste",
                n_features=64
            )

            candidate.fit(X, lengths)
            score = candidate.score(X, lengths)

            print(
                f"HMM initialization {attempt + 1}/{self.n_init}: "
                f"log_likelihood={score:.2f}, "
                f"converged={candidate.monitor_.converged}"
            )

            if np.isfinite(score) and score > best_score:
                best_score = score
                best_hmm = candidate

        if best_hmm is None:
            raise RuntimeError("All HMM initializations failed.")

        hmm = best_hmm

        print(f"Selected HMM log-likelihood: {best_score:.2f}")

        # Generate enriched signatures for all sequences
        signatures = np.vstack([
            enriched_signature(hmm, sequence)
            for sequence in sequences
        ])

        print(f"Enriched signature dimensions: {signatures.shape[1]}")

        # Map each identity-platform sequence to its signature
        index = {
            (row.unified_user_id, row.platform): i
            for i, row in enumerate(
                frame.itertuples(index=False)
            )
        }

        rng = np.random.default_rng(self.seed)
        pairs = {}

        for split in ("train", "validation", "test"):
            part = frame[frame["split"] == split]

            users = {}

            for row in part.itertuples(index=False):
                users.setdefault(
                    row.unified_user_id, {}
                )[row.platform] = index[
                    (row.unified_user_id, row.platform)
                ]

            # Positive pairs: same identity, different platforms
            positive = []

            for _, platforms in users.items():
                platform_names = sorted(platforms)

                for i in range(len(platform_names)):
                    for j in range(i + 1, len(platform_names)):
                        p1 = platform_names[i]
                        p2 = platform_names[j]

                        positive.append((
                            platforms[p1],
                            platforms[p2],
                            1
                        ))

            # Negative pairs: different identities, different platforms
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
                f"{min(len(negative), len(positive))} negative pairs"
            )

        def pair_features(rows):
            if not rows:
                raise ValueError("No pairs generated for split.")

            return np.vstack([
                np.concatenate([
                    np.abs(signatures[a] - signatures[b]),
                    signatures[a] * signatures[b]
                ])
                for a, b, _ in rows
            ])

        # Train pairwise identity classifier
        X_train = pair_features(pairs["train"])
        y_train = np.array([
            label for _, _, label in pairs["train"]
        ])

        if len(np.unique(y_train)) < 2:
            raise ValueError("Training pairs must contain both classes.")

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.seed
            )
        )

        model.fit(X_train, y_train)

        # Save enriched model separately from the original baseline
        joblib.dump(
            {
                "hmm": hmm,
                "classifier": model,
                "signature_dimensions": signatures.shape[1],
                "states": self.states,
                "iterations": self.iterations,
                "n_init": self.n_init
            },
            MODELS / "behavioural_hmm_enriched.joblib"
        )

        # Evaluate validation and test splits
        for split in ("validation", "test"):
            rows = pairs[split]

            X_split = pair_features(rows)
            y_split = np.array([
                label for _, _, label in rows
            ])

            scores = model.predict_proba(X_split)[:, 1]
            predictions = (scores >= 0.5).astype(int)

            save_result(
                "behavioural_hmm_enriched",
                split,
                y_split,
                predictions,
                scores
            )
