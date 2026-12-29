from __future__ import annotations

import json
import pickle
from pathlib import Path
from datetime import datetime
from collections.abc import Mapping

import joblib
import numpy as np
import pandas as pd

from hmmlearn.hmm import CategoricalHMM
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from attackers.common import ROOT, MODELS


# CELink remains in Downloads until its experiments are complete.
CELINK_ROOT = ROOT  # CELink dataset directory is expected inside the AMIPO project root.
RESULTS_ROOT = ROOT / "results" / "attackers" / "celink"
METRICS_DIR = RESULTS_ROOT / "metrics"
PREDICTIONS_DIR = RESULTS_ROOT / "predictions"
MODELS_DIR = MODELS / "celink"

for directory in (METRICS_DIR, PREDICTIONS_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SYMBOLS = 64
DEFAULT_STATES = 8
DEFAULT_ITERATIONS = 30
DEFAULT_N_INIT = 3
MAX_EVENTS_PER_ACCOUNT = 600


def load_pickle(path: Path):
    # Only load the CELink files obtained from the trusted dataset source.
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")

def find_timeline_file(folder: Path, candidates: list[str]) -> Path:
    for name in candidates:
        candidate = folder / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find any of {candidates} in {folder}"
    )


def normalise_account_id(value) -> str:
    return str(value)


def parse_timestamp(value):
    if isinstance(value, (datetime, pd.Timestamp, np.datetime64)):
        parsed = pd.Timestamp(value)
    elif isinstance(value, (int, float, np.integer, np.floating)):
        # Numeric timestamps are interpreted as Unix seconds.
        parsed = pd.to_datetime(float(value), unit="s", utc=True)
    elif isinstance(value, str):
        parsed = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.isna(parsed):
            return None
    else:
        return None

    # Use one consistent timezone representation so sorting and gap
    # calculations work for both naive and timezone-aware source timestamps.
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed.to_pydatetime()
    return None


def event_timestamp(event):
    """
    CELink timeline layouts:
      Foursquare/Flickr: [venue-or-empty, timestamp, text]
      Twitter/Yelp:      [text, timestamp]
    The timestamp is at index 1 in both layouts.
    """
    if isinstance(event, Mapping):
        for key in ("timestamp", "time", "datetime", "created_at", "date"):
            if key in event:
                return parse_timestamp(event[key])
        return None

    if isinstance(event, (list, tuple)) and len(event) >= 2:
        return parse_timestamp(event[1])

    return None


def make_temporal_sequence(events, max_events=MAX_EVENTS_PER_ACCOUNT):
    """
    Convert timestamped events into 64 symbols:
      hour_bin:   4 bins (six-hour periods)
      gap_bin:    4 bins (<1h, 1-6h, 6-24h, >=24h)
      weekday_bin: 4 bins (Mon-Tue, Wed-Thu, Fri, Sat-Sun)

    Symbol = hour_bin * 16 + gap_bin * 4 + weekday_bin.
    """
    timestamps = []
    for event in events:
        timestamp = event_timestamp(event)
        if timestamp is not None:
            timestamps.append(timestamp)

    if not timestamps:
        return np.asarray([], dtype=np.int64)

    timestamps.sort()

    # Bound very long timelines while preserving their temporal coverage.
    if len(timestamps) > max_events:
        positions = np.linspace(
            0, len(timestamps) - 1, num=max_events, dtype=np.int64
        )
        timestamps = [timestamps[i] for i in positions]

    symbols = []
    previous = None

    for timestamp in timestamps:
        hour_bin = min(timestamp.hour // 6, 3)

        if previous is None:
            gap_bin = 0
        else:
            gap_hours = max(
                (timestamp - previous).total_seconds() / 3600.0, 0.0
            )
            if gap_hours < 1:
                gap_bin = 0
            elif gap_hours < 6:
                gap_bin = 1
            elif gap_hours < 24:
                gap_bin = 2
            else:
                gap_bin = 3

        weekday = timestamp.weekday()
        if weekday <= 1:
            weekday_bin = 0
        elif weekday <= 3:
            weekday_bin = 1
        elif weekday == 4:
            weekday_bin = 2
        else:
            weekday_bin = 3

        symbols.append(hour_bin * 16 + gap_bin * 4 + weekday_bin)
        previous = timestamp

    return np.asarray(symbols, dtype=np.int64)


def load_variant(folder_name: str):
    folder = CELINK_ROOT / folder_name
    if not folder.is_dir():
        raise FileNotFoundError(f"CELink dataset folder not found: {folder}")

    x_train = load_pickle(folder / "x_train")
    y_train = np.asarray(load_pickle(folder / "y_train"), dtype=np.int64)
    x_test = load_pickle(folder / "x_test")
    y_test = np.asarray(load_pickle(folder / "y_test"), dtype=np.int64)

    if folder_name == "foursquare_twitter":
        first_timeline_path = folder / "foursquare_checkins"
        second_timeline_path = find_timeline_file(
            folder, ["twitter_uid_tweeets", "twitter_uid_tweets"]
        )
        first_name, second_name = "foursquare", "twitter"
    elif folder_name == "flickr_yelp":
        # These filenames are inherited from the original code and are
        # misleading: the first timeline is Flickr and the second is Yelp.
        first_timeline_path = folder / "foursquare_checkins"
        second_timeline_path = find_timeline_file(
            folder, ["twitter_uid_tweets", "twitter_uid_tweeets"]
        )
        first_name, second_name = "flickr", "yelp"
    else:
        raise ValueError(f"Unsupported CELink variant: {folder_name}")

    first_timeline = load_pickle(first_timeline_path)
    second_timeline = load_pickle(second_timeline_path)

    def normalise_timeline(timeline):
        return {
            normalise_account_id(account_id): events
            for account_id, events in timeline.items()
        }

    first_timeline = normalise_timeline(first_timeline)
    second_timeline = normalise_timeline(second_timeline)

    return {
        "folder": folder,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "first_timeline": first_timeline,
        "second_timeline": second_timeline,
        "first_name": first_name,
        "second_name": second_name,
    }


def normalise_pairs(pairs):
    result = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise ValueError(f"Unexpected CELink pair structure: {pair!r}")
        result.append((
            normalise_account_id(pair[0]),
            normalise_account_id(pair[1]),
        ))
    return result


def account_sequences(dataset):
    sequences = {}
    missing = {"first": 0, "second": 0}

    for account_id, events in dataset["first_timeline"].items():
        sequences[(dataset["first_name"], account_id)] = (
            make_temporal_sequence(events)
        )

    for account_id, events in dataset["second_timeline"].items():
        sequences[(dataset["second_name"], account_id)] = (
            make_temporal_sequence(events)
        )

    return sequences


def pair_account_keys(pairs, dataset):
    keys = []
    for first_id, second_id in pairs:
        keys.append((
            (dataset["first_name"], first_id),
            (dataset["second_name"], second_id),
        ))
    return keys


def signature(model, observations):
    obs = np.asarray(observations, dtype=np.int64)
    if obs.ndim != 1 or len(obs) == 0:
        raise ValueError("Cannot generate a signature from an empty sequence.")
    if np.any((obs < 0) | (obs >= N_SYMBOLS)):
        raise ValueError("Categorical observations must be in [0, 63].")

    posterior = model.predict_proba(obs.reshape(-1, 1))
    n_states = model.n_components

    occupancy = posterior.mean(axis=0)
    transitions = np.zeros((n_states, n_states), dtype=np.float64)
    if len(posterior) > 1:
        transitions = posterior[:-1].T @ posterior[1:]
        transitions /= max(transitions.sum(), 1e-12)

    symbol_frequency = np.bincount(
        obs, minlength=N_SYMBOLS
    ).astype(np.float64)
    symbol_frequency /= max(symbol_frequency.sum(), 1.0)

    component_values = (
        obs // 16,
        (obs // 4) % 4,
        obs % 4,
    )
    component_transitions = []
    for values in component_values:
        counts = np.zeros((4, 4), dtype=np.float64)
        if len(values) > 1:
            np.add.at(counts, (values[:-1], values[1:]), 1)
            counts /= max(counts.sum(), 1.0)
        component_transitions.append(counts.ravel())

    nonzero = symbol_frequency > 0
    entropy = -np.sum(
        symbol_frequency[nonzero] * np.log(symbol_frequency[nonzero])
    ) / np.log(N_SYMBOLS)

    unique_ratio = np.count_nonzero(symbol_frequency) / N_SYMBOLS
    run_lengths = np.diff(np.r_[
        0,
        np.flatnonzero(np.diff(obs) != 0) + 1,
        len(obs),
    ])
    mean_run = np.mean(run_lengths) / len(obs)
    transition_rate = (
        np.mean(obs[1:] != obs[:-1]) if len(obs) > 1 else 0.0
    )

    return np.concatenate([
        occupancy,
        transitions.ravel(),
        symbol_frequency,
        *component_transitions,
        np.asarray(
            [entropy, unique_ratio, mean_run, transition_rate],
            dtype=np.float64,
        ),
    ]).astype(np.float32)


def fit_population_hmm(sequences, fit_account_keys, states, iterations, n_init, seed):
    training_sequences = []
    seen = set()

    for key in fit_account_keys:
        if key in seen:
            continue
        seen.add(key)
        sequence = sequences.get(key)
        if sequence is not None and len(sequence) > 0:
            training_sequences.append(sequence)

    if len(training_sequences) < states:
        raise ValueError(
            f"Only {len(training_sequences)} non-empty training account "
            f"sequences are available for a {states}-state HMM."
        )

    lengths = [len(sequence) for sequence in training_sequences]
    observations = np.concatenate([
        sequence.reshape(-1, 1) for sequence in training_sequences
    ])

    best_model = None
    best_score = -np.inf

    for attempt in range(n_init):
        candidate = CategoricalHMM(
            n_components=states,
            n_iter=iterations,
            random_state=seed + attempt,
            verbose=False,
            init_params="ste",
            params="ste",
            n_features=N_SYMBOLS,
        )
        candidate.fit(observations, lengths)
        score = candidate.score(observations, lengths)

        print(
            f"  HMM init {attempt + 1}/{n_init}: "
            f"log_likelihood={score:.2f}, "
            f"converged={candidate.monitor_.converged}"
        )

        if np.isfinite(score) and score > best_score:
            best_score = score
            best_model = candidate

    if best_model is None:
        raise RuntimeError("All CELink HMM initializations failed.")

    print(f"  Selected HMM training log-likelihood: {best_score:.2f}")
    return best_model


def pair_feature_matrix(pairs, labels, dataset, signatures):
    features = []
    valid_labels = []
    kept_pairs = []

    for (left_key, right_key), label in zip(pairs, labels):
        if left_key not in signatures or right_key not in signatures:
            continue
        left = signatures[left_key]
        right = signatures[right_key]
        features.append(np.concatenate([
            np.abs(left - right),
            left * right,
        ]))
        valid_labels.append(int(label))
        kept_pairs.append((left_key, right_key))

    if not features:
        raise ValueError("No valid pairs remain after sequence filtering.")

    return (
        np.vstack(features),
        np.asarray(valid_labels, dtype=np.int64),
        kept_pairs,
    )


def metric_dict(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(np.int64)
    result = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "n_pairs": int(len(y_true)),
        "positive_pairs": int(np.sum(y_true == 1)),
        "negative_pairs": int(np.sum(y_true == 0)),
    }
    return result, predictions


def choose_threshold(y_true, scores):
    candidates = np.unique(np.concatenate([
        np.linspace(0.05, 0.95, 181),
        scores,
    ]))
    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int64)
        value = f1_score(y_true, predictions, zero_division=0)
        if value > best_f1:
            best_f1 = value
            best_threshold = float(threshold)

    return best_threshold


class CelinkBehaviouralAttacker:
    def __init__(
        self,
        states=DEFAULT_STATES,
        iterations=DEFAULT_ITERATIONS,
        n_init=DEFAULT_N_INIT,
        seed=SEED,
        validation_size=0.20,
    ):
        self.states = states
        self.iterations = iterations
        self.n_init = n_init
        self.seed = seed
        self.validation_size = validation_size

    def run_variant(self, variant):
        print(f"\n{'=' * 72}\nCELINK BEHAVIOURAL: {variant}\n{'=' * 72}")
        dataset = load_variant(variant)

        train_pairs = normalise_pairs(dataset["x_train"])
        test_pairs = normalise_pairs(dataset["x_test"])
        y_train_all = dataset["y_train"]
        y_test = dataset["y_test"]

        if len(train_pairs) != len(y_train_all):
            raise ValueError("x_train and y_train lengths do not match.")
        if len(test_pairs) != len(y_test):
            raise ValueError("x_test and y_test lengths do not match.")
        if set(np.unique(y_train_all)) != {0, 1}:
            raise ValueError("CELink training labels must contain 0 and 1.")
        if set(np.unique(y_test)) != {0, 1}:
            raise ValueError("CELink test labels must contain 0 and 1.")

        # Pair-level stratification is used only to derive validation from
        # CELink's training partition. The supplied test set remains untouched.
        fit_indices, val_indices = train_test_split(
            np.arange(len(train_pairs)),
            test_size=self.validation_size,
            random_state=self.seed,
            stratify=y_train_all,
        )

        fit_pairs = [train_pairs[i] for i in fit_indices]
        val_pairs = [train_pairs[i] for i in val_indices]
        y_fit = y_train_all[fit_indices]
        y_val = y_train_all[val_indices]

        sequences = account_sequences(dataset)
        fit_keys = [
            key
            for pair in pair_account_keys(fit_pairs, dataset)
            for key in pair
        ]

        print(
            f"Pairs: fit={len(fit_pairs)}, validation={len(val_pairs)}, "
            f"test={len(test_pairs)}"
        )
        print(
            f"Timeline accounts: first={len(dataset['first_timeline'])}, "
            f"second={len(dataset['second_timeline'])}"
        )

        hmm = fit_population_hmm(
            sequences,
            fit_keys,
            self.states,
            self.iterations,
            self.n_init,
            self.seed,
        )

        # Generate signatures for accounts that occur in any split.
        all_pair_rows = fit_pairs + val_pairs + test_pairs
        all_keys = {
            key
            for pair in pair_account_keys(all_pair_rows, dataset)
            for key in pair
        }
        signatures = {}
        missing_or_empty = 0

        for key in all_keys:
            sequence = sequences.get(key)
            if sequence is None or len(sequence) == 0:
                missing_or_empty += 1
                continue
            signatures[key] = signature(hmm, sequence)

        print(
            f"Account signatures: {len(signatures)}; "
            f"missing/empty timelines: {missing_or_empty}"
        )

        # Convert raw CELink (first_account_id, second_account_id) pairs
        # into the platform-qualified keys used by the signature dictionary.
        fit_signature_pairs = pair_account_keys(fit_pairs, dataset)
        val_signature_pairs = pair_account_keys(val_pairs, dataset)
        test_signature_pairs = pair_account_keys(test_pairs, dataset)

        X_fit, y_fit_valid, fit_kept = pair_feature_matrix(
            fit_signature_pairs, y_fit, dataset, signatures
        )
        X_val, y_val_valid, val_kept = pair_feature_matrix(
            val_signature_pairs, y_val, dataset, signatures
        )
        X_test, y_test_valid, test_kept = pair_feature_matrix(
            test_signature_pairs, y_test, dataset, signatures
        )

        if len(np.unique(y_fit_valid)) != 2:
            raise ValueError("Filtered CELink fit pairs contain one class only.")
        if len(np.unique(y_val_valid)) != 2:
            raise ValueError("Filtered CELink validation pairs contain one class only.")
        if len(np.unique(y_test_valid)) != 2:
            raise ValueError("Filtered CELink test pairs contain one class only.")

        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=self.seed,
            ),
        )
        classifier.fit(X_fit, y_fit_valid)

        validation_scores = classifier.predict_proba(X_val)[:, 1]
        threshold = choose_threshold(y_val_valid, validation_scores)

        test_scores = classifier.predict_proba(X_test)[:, 1]
        test_metrics, test_predictions = metric_dict(
            y_test_valid, test_scores, threshold
        )
        validation_metrics, validation_predictions = metric_dict(
            y_val_valid, validation_scores, threshold
        )

        name = f"celink_behavioural_{variant}"
        model_path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(
            {
                "hmm": hmm,
                "classifier": classifier,
                "states": self.states,
                "iterations": self.iterations,
                "n_init": self.n_init,
                "threshold": threshold,
                "symbol_definition": (
                    "hour_bin*16 + gap_bin*4 + weekday_bin; "
                    "4 bins per component"
                ),
                "first_platform": dataset["first_name"],
                "second_platform": dataset["second_name"],
            },
            model_path,
        )

        for split_name, y, scores, predictions, metrics in (
            (
                "validation",
                y_val_valid,
                validation_scores,
                validation_predictions,
                validation_metrics,
            ),
            (
                "test",
                y_test_valid,
                test_scores,
                test_predictions,
                test_metrics,
            ),
        ):
            metrics_path = METRICS_DIR / f"{name}_{split_name}.json"
            with metrics_path.open("w") as handle:
                json.dump(metrics, handle, indent=2)

            prediction_path = PREDICTIONS_DIR / f"{name}_{split_name}.parquet"
            pd.DataFrame({
                "y_true": y,
                "y_pred": predictions,
                "score": scores,
            }).to_parquet(prediction_path, index=False)

            print(
                f"{split_name:10s} "
                + " | ".join(
                    f"{key}={value:.4f}"
                    for key, value in metrics.items()
                    if isinstance(value, float)
                )
            )

        summary = {
            "variant": variant,
            "first_platform": dataset["first_name"],
            "second_platform": dataset["second_name"],
            "original_train_pairs": int(len(train_pairs)),
            "fit_pairs_after_filtering": int(len(y_fit_valid)),
            "validation_pairs_after_filtering": int(len(y_val_valid)),
            "test_pairs_after_filtering": int(len(y_test_valid)),
            "missing_or_empty_account_timelines": int(missing_or_empty),
            "threshold_selected_on_validation": float(threshold),
            "validation": validation_metrics,
            "test": test_metrics,
            "validation_note": (
                "Validation is a stratified pair-level holdout from CELink "
                "training pairs; it is not guaranteed to be account-disjoint "
                "from the fit subset."
            ),
        }

        with (METRICS_DIR / f"{name}_summary.json").open("w") as handle:
            json.dump(summary, handle, indent=2)

        print(f"Saved model: {model_path}")
        print(f"Saved metrics and predictions under: {RESULTS_ROOT}")
        return summary

    def run(self):
        summaries = {}
        for variant in ("flickr_yelp", "foursquare_twitter"):
            summaries[variant] = self.run_variant(variant)
        return summaries


if __name__ == "__main__":
    attacker = CelinkBehaviouralAttacker()
    attacker.run()
