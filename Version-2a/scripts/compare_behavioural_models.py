#!/usr/bin/env python3
"""
Behavioural attacker comparison for AMIPO Version-2.

Approach A: keep the existing raw/enriched pair signatures fixed and compare
classifiers (Logistic Regression, Random Forest, Extra Trees, RBF-SVM, MLP,
and CatBoost when installed).

Approach B: learn sequence representations directly with Siamese GRU and
Siamese LSTM pair classifiers (PyTorch required).

Reads:
    data/sequences/xsitetraj_hmm.parquet

Writes all new artifacts under:
    results/attackers/behavioural_experiments/
    results/models/behavioural_experiments/

This script does not overwrite the existing behavioural attacker outputs.
Run from the Version-2 project root:
    python scripts/compare_behavioural_models.py
"""

from __future__ import annotations

import argparse
import json
import random
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score, average_precision_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from hmmlearn.hmm import CategoricalHMM

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/sequences/xsitetraj_hmm.parquet"
RESULTS_DIR = ROOT / "results/attackers/behavioural_experiments"
MODELS_DIR = ROOT / "results/models/behavioural_experiments"
SEED = 42


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def raw_signature(observations: np.ndarray) -> np.ndarray:
    obs = np.asarray(observations, dtype=np.int64)
    if obs.ndim != 1 or len(obs) == 0 or np.any((obs < 0) | (obs >= 64)):
        raise ValueError("Each sequence must be non-empty and contain symbols in [0, 63].")

    freq = np.bincount(obs, minlength=64).astype(np.float64)
    freq /= max(freq.sum(), 1.0)

    components = [obs // 16, (obs // 4) % 4, obs % 4]
    transitions = []
    for values in components:
        counts = np.zeros((4, 4), dtype=np.float64)
        if len(values) > 1:
            np.add.at(counts, (values[:-1], values[1:]), 1)
            counts /= max(counts.sum(), 1.0)
        transitions.append(counts.ravel())

    nz = freq > 0
    entropy = -np.sum(freq[nz] * np.log(freq[nz])) / np.log(64)
    unique_ratio = np.count_nonzero(freq) / 64
    boundaries = np.r_[0, np.flatnonzero(np.diff(obs) != 0) + 1, len(obs)]
    mean_run = np.mean(np.diff(boundaries)) / len(obs)
    transition_rate = np.mean(obs[1:] != obs[:-1]) if len(obs) > 1 else 0.0

    return np.concatenate([
        freq, *transitions,
        np.array([entropy, unique_ratio, mean_run, transition_rate]),
    ]).astype(np.float32)


def enriched_signature(model, observations: np.ndarray) -> np.ndarray:
    obs = np.asarray(observations, dtype=np.int64)
    posterior = model.predict_proba(obs.reshape(-1, 1))
    n_states = model.n_components
    occupancy = posterior.mean(axis=0)

    hmm_transitions = np.zeros((n_states, n_states), dtype=np.float64)
    if len(posterior) > 1:
        hmm_transitions = posterior[:-1].T @ posterior[1:]
        hmm_transitions /= max(hmm_transitions.sum(), 1e-12)

    freq = np.bincount(obs, minlength=64).astype(np.float64)
    freq /= max(freq.sum(), 1.0)

    components = [obs // 16, (obs // 4) % 4, obs % 4]
    component_transitions = []
    for values in components:
        counts = np.zeros((4, 4), dtype=np.float64)
        if len(values) > 1:
            np.add.at(counts, (values[:-1], values[1:]), 1)
            counts /= max(counts.sum(), 1.0)
        component_transitions.append(counts.ravel())

    nz = freq > 0
    entropy = -np.sum(freq[nz] * np.log(freq[nz])) / np.log(64)
    unique_ratio = np.count_nonzero(freq) / 64
    boundaries = np.r_[0, np.flatnonzero(np.diff(obs) != 0) + 1, len(obs)]
    mean_run = np.mean(np.diff(boundaries)) / len(obs)
    transition_rate = np.mean(obs[1:] != obs[:-1]) if len(obs) > 1 else 0.0

    return np.concatenate([
        occupancy, hmm_transitions.ravel(), freq, *component_transitions,
        np.array([entropy, unique_ratio, mean_run, transition_rate]),
    ]).astype(np.float32)


def build_pairs(frame: pd.DataFrame, seed: int):
    """Reproduce the existing within-split positive/random-negative protocol."""
    rng = np.random.default_rng(seed)
    index = {
        (r.unified_user_id, r.platform): i
        for i, r in enumerate(frame.itertuples(index=False))
    }
    pairs = {}

    for split in ("train", "validation", "test"):
        part = frame[frame["split"] == split]
        users = {}
        for r in part.itertuples(index=False):
            users.setdefault(r.unified_user_id, {})[r.platform] = index[
                (r.unified_user_id, r.platform)
            ]

        positives = []
        for platform_map in users.values():
            names = sorted(platform_map)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    positives.append((platform_map[names[i]], platform_map[names[j]], 1))

        negatives = []
        # Index users by platform so candidate lookup does not scan every
        # identity for every source identity.
        users_by_platform = {}
        for other_uid, other_platforms in users.items():
            for platform_name in other_platforms:
                users_by_platform.setdefault(platform_name, []).append(other_uid)

        for uid, platform_map in users.items():
            for p1 in platform_map:
                for p2 in platform_map:
                    if p1 >= p2:
                        continue
                    candidates = [
                        other for other in users_by_platform.get(p2, [])
                        if other != uid
                    ]
                    if candidates:
                        other = candidates[int(rng.integers(len(candidates)))]
                        negatives.append((platform_map[p1], users[other][p2], 0))

        rng.shuffle(negatives)
        split_pairs = positives + negatives[:len(positives)]
        rng.shuffle(split_pairs)
        pairs[split] = split_pairs

        print(
            f"{split}: {len(positives)} positive, "
            f"{min(len(negatives), len(positives))} negative, "
            f"{len(split_pairs)} total"
        )
    return pairs


def pair_matrix(signatures: np.ndarray, rows):
    return np.vstack([
        np.concatenate([
            np.abs(signatures[a] - signatures[b]),
            signatures[a] * signatures[b],
        ])
        for a, b, _ in rows
    ])


def metrics(y_true, scores, threshold=0.5):
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
    }


def choose_threshold(y_true, scores):
    # Threshold selection uses validation only.
    candidates = np.unique(np.r_[0.05, np.linspace(0.1, 0.9, 81), 0.95, scores])
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        value = f1_score(y_true, np.asarray(scores) >= threshold, zero_division=0)
        if value > best_f1:
            best_threshold, best_f1 = float(threshold), float(value)
    return best_threshold


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=float) + "\n")


def run_classifiers(frame, pairs, seed, include_catboost=True):
    print("\n=== APPROACH A: fixed signatures, different classifiers ===")
    sequences = [np.asarray(x, dtype=np.int64) for x in frame["observations"]]
    raw = np.vstack([raw_signature(x) for x in sequences])

    # HMM is fitted on training sequences only.
    train_idx = np.flatnonzero(frame["split"].to_numpy() == "train")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(train_idx, min(len(train_idx), 5000), replace=False)
    train_seqs = [sequences[i] for i in chosen]
    lengths = [len(x) for x in train_seqs]
    hmm_x = np.concatenate([x.reshape(-1, 1) for x in train_seqs], axis=0)

    best_hmm, best_ll = None, -np.inf
    for attempt in range(5):
        hmm = CategoricalHMM(
            n_components=8, n_iter=30, random_state=seed + attempt,
            verbose=False, init_params="ste", params="ste", n_features=64,
        )
        hmm.fit(hmm_x, lengths)
        ll = hmm.score(hmm_x, lengths)
        print(
            f"HMM init {attempt + 1}/5: log_likelihood={ll:.2f}, "
            f"converged={hmm.monitor_.converged}"
        )
        if np.isfinite(ll) and ll > best_ll:
            best_hmm, best_ll = hmm, ll
    if best_hmm is None:
        raise RuntimeError("All HMM initializations failed.")

    enriched = np.vstack([enriched_signature(best_hmm, x) for x in sequences])
    joblib.dump(best_hmm, MODELS_DIR / "population_hmm.joblib")

    all_results = []
    classifier_factories = {
        "logistic_regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed,
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=seed,
        ),
        "rbf_svm": lambda: make_pipeline(
            StandardScaler(),
            SVC(C=2.0, kernel="rbf", probability=True, class_weight="balanced",
                random_state=seed),
        ),
        "mlp": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                          alpha=1e-4, batch_size=256, learning_rate_init=1e-3,
                          max_iter=150, early_stopping=True, n_iter_no_change=15,
                          random_state=seed),
        ),
    }

    if include_catboost:
        try:
            from catboost import CatBoostClassifier
            classifier_factories["catboost"] = lambda: CatBoostClassifier(
                iterations=1200, depth=7, learning_rate=0.03,
                loss_function="Logloss", eval_metric="AUC",
                auto_class_weights="Balanced", random_seed=seed,
                allow_writing_files=False, verbose=False, thread_count=-1,
            )
        except ImportError:
            print("CatBoost not installed; skipping CatBoost.")

    for representation_name, signatures in (("raw", raw), ("hmm_enriched", enriched)):
        print(f"\n--- Representation: {representation_name} ({signatures.shape[1]} dims) ---")
        matrices = {s: pair_matrix(signatures, pairs[s]) for s in pairs}
        labels = {
            s: np.asarray([label for _, _, label in pairs[s]], dtype=np.int64)
            for s in pairs
        }
        for model_name, factory in classifier_factories.items():
            started = time.time()
            model = factory()
            model.fit(matrices["train"], labels["train"])
            val_scores = model.predict_proba(matrices["validation"])[:, 1]
            threshold = choose_threshold(labels["validation"], val_scores)
            test_scores = model.predict_proba(matrices["test"])[:, 1]

            result = {
                "approach": "A",
                "representation": representation_name,
                "model": model_name,
                "validation": metrics(labels["validation"], val_scores, threshold),
                "test": metrics(labels["test"], test_scores, threshold),
                "seconds": round(time.time() - started, 2),
            }
            all_results.append(result)
            print(
                f"{model_name:20s} "
                f"val F1={result['validation']['f1']:.4f} "
                f"test F1={result['test']['f1']:.4f} "
                f"test ROC-AUC={result['test']['roc_auc']:.4f} "
                f"test PR-AUC={result['test']['pr_auc']:.4f}"
            )
            model_path = MODELS_DIR / f"{representation_name}_{model_name}.joblib"
            joblib.dump(model, model_path)
            save_json(
                RESULTS_DIR / f"{representation_name}_{model_name}.json",
                result,
            )
    return all_results


def run_siamese(frame, pairs, seed, epochs=12, batch_size=128, max_length=256):
    print("\n=== APPROACH B: Siamese GRU and LSTM sequence encoders ===")
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset, DataLoader
    except ImportError as exc:
        print(f"PyTorch unavailable; skipping Approach B ({exc}).")
        return []

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Neural device:", device)

    seqs = []
    for x in frame["observations"]:
        arr = np.asarray(x, dtype=np.int64)
        # Keep the most recent max_length observations consistently.
        seqs.append(arr[-max_length:] if len(arr) > max_length else arr)

    class PairDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, idx):
            a, b, y = self.rows[idx]
            return seqs[a], seqs[b], float(y)

    def collate(batch):
        left, right, labels = zip(*batch)
        lengths_l = torch.tensor([len(x) for x in left], dtype=torch.long)
        lengths_r = torch.tensor([len(x) for x in right], dtype=torch.long)
        max_l, max_r = int(lengths_l.max()), int(lengths_r.max())
        x_l = torch.zeros((len(left), max_l), dtype=torch.long)
        x_r = torch.zeros((len(right), max_r), dtype=torch.long)
        for i, x in enumerate(left):
            x_l[i, :len(x)] = torch.as_tensor(x + 1, dtype=torch.long)
        for i, x in enumerate(right):
            x_r[i, :len(x)] = torch.as_tensor(x + 1, dtype=torch.long)
        return (
            x_l, lengths_l, x_r, lengths_r,
            torch.tensor(labels, dtype=torch.float32),
        )

    class Siamese(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.embedding = nn.Embedding(65, 32, padding_idx=0)
            if kind == "gru":
                self.encoder = nn.GRU(
                    32, 96, batch_first=True, bidirectional=True,
                )
            else:
                self.encoder = nn.LSTM(
                    32, 96, batch_first=True, bidirectional=True,
                )
            self.head = nn.Sequential(
                nn.Linear(768, 128), nn.ReLU(), nn.Dropout(0.25),
                nn.Linear(128, 1),
            )

        def encode(self, x, lengths):
            embedded = self.embedding(x)
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False,
            )
            packed_out, _ = self.encoder(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                packed_out, batch_first=True,
            )
            mask = torch.arange(out.size(1), device=out.device)[None, :] < lengths.to(out.device)[:, None]
            mask_f = mask.unsqueeze(-1).float()
            mean = (out * mask_f).sum(1) / lengths.to(out.device).unsqueeze(1).clamp_min(1)
            masked = out.masked_fill(~mask.unsqueeze(-1), -1e9)
            maximum = masked.max(1).values
            return torch.cat([mean, maximum], dim=1)

        def forward(self, xl, ll, xr, lr):
            a = self.encode(xl, ll)
            b = self.encode(xr, lr)
            pair = torch.cat([torch.abs(a - b), a * b], dim=1)
            return self.head(pair).squeeze(1)

    outputs = []
    for kind in ("gru", "lstm"):
        started = time.time()
        model = Siamese(kind).to(device)
        train_loader = DataLoader(
            PairDataset(pairs["train"]), batch_size=batch_size,
            shuffle=True, collate_fn=collate,
        )
        val_loader = DataLoader(
            PairDataset(pairs["validation"]), batch_size=batch_size,
            shuffle=False, collate_fn=collate,
        )
        test_loader = DataLoader(
            PairDataset(pairs["test"]), batch_size=batch_size,
            shuffle=False, collate_fn=collate,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()
        best_state, best_val_auc, best_epoch = None, -np.inf, 0
        patience, stale = 3, 0

        def collect(loader, train=False):
            labels_all, scores_all = [], []
            model.train(train)
            for xl, ll, xr, lr, y in loader:
                xl, xr, y = xl.to(device), xr.to(device), y.to(device)
                if train:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(train):
                    logits = model(xl, ll, xr, lr)
                    loss = criterion(logits, y)
                    if train:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                labels_all.extend(y.detach().cpu().numpy().tolist())
                scores_all.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            return np.asarray(labels_all), np.asarray(scores_all)

        for epoch in range(1, epochs + 1):
            train_y, train_s = collect(train_loader, train=True)
            val_y, val_s = collect(val_loader, train=False)
            val_auc = roc_auc_score(val_y, val_s)
            val_f1 = f1_score(val_y, val_s >= 0.5, zero_division=0)
            print(
                f"{kind.upper()} epoch {epoch:02d}/{epochs}: "
                f"train F1={f1_score(train_y, train_s >= .5, zero_division=0):.4f} "
                f"val F1={val_f1:.4f} val ROC-AUC={val_auc:.4f}"
            )
            if val_auc > best_val_auc:
                best_val_auc, best_epoch, stale = val_auc, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break

        model.load_state_dict(best_state)
        val_y, val_s = collect(val_loader, train=False)
        threshold = choose_threshold(val_y, val_s)
        test_y, test_s = collect(test_loader, train=False)
        result = {
            "approach": "B",
            "representation": "learned_sequence",
            "model": f"siamese_{kind}",
            "best_epoch": best_epoch,
            "validation": metrics(val_y, val_s, threshold),
            "test": metrics(test_y, test_s, threshold),
            "seconds": round(time.time() - started, 2),
            "max_length": max_length,
        }
        outputs.append(result)
        print(
            f"{kind.upper()} BEST epoch={best_epoch} "
            f"val F1={result['validation']['f1']:.4f} "
            f"test F1={result['test']['f1']:.4f} "
            f"test ROC-AUC={result['test']['roc_auc']:.4f} "
            f"test PR-AUC={result['test']['pr_auc']:.4f}"
        )
        torch.save(model.state_dict(), MODELS_DIR / f"siamese_{kind}.pt")
        save_json(RESULTS_DIR / f"siamese_{kind}.json", result)
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-neural", action="store_true")
    parser.add_argument("--skip-catboost", action="store_true")
    parser.add_argument(
        "--neural-only", action="store_true",
        help="Skip Approach A and append neural results to the existing comparison.",
    )
    parser.add_argument("--neural-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    seed_everything(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    frame = pd.read_parquet(DATA_PATH).reset_index(drop=True)
    required = {"unified_user_id", "platform", "split", "observations"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    print("Dataset:", DATA_PATH)
    print("Rows:", len(frame))
    print("Split counts:", frame["split"].value_counts().to_dict())
    print("Sequence length median:", float(frame["observations"].map(len).median()))
    print("Output directory:", RESULTS_DIR)

    pairs = build_pairs(frame, args.seed)
    all_results = []
    previous_summary = RESULTS_DIR / "comparison_summary.json"
    if args.neural_only:
        if previous_summary.exists():
            all_results = json.loads(previous_summary.read_text())
            print(f"Loaded {len(all_results)} existing Approach A results.")
        else:
            print("No previous comparison_summary.json found; starting with neural results only.")
    else:
        all_results = run_classifiers(
            frame, pairs, args.seed, include_catboost=not args.skip_catboost,
        )

    if not args.skip_neural:
        all_results.extend(run_siamese(
            frame, pairs, args.seed, epochs=args.neural_epochs,
            batch_size=args.batch_size, max_length=args.max_length,
        ))

    summary = pd.DataFrame([
        {
            "approach": r["approach"],
            "representation": r["representation"],
            "model": r["model"],
            "val_f1": r["validation"]["f1"],
            "val_roc_auc": r["validation"]["roc_auc"],
            "test_f1": r["test"]["f1"],
            "test_roc_auc": r["test"]["roc_auc"],
            "test_pr_auc": r["test"]["pr_auc"],
            "seconds": r["seconds"],
        }
        for r in all_results
    ]).sort_values(["test_roc_auc", "test_f1"], ascending=False)
    summary_path = RESULTS_DIR / "comparison_summary.csv"
    summary.to_csv(summary_path, index=False)
    save_json(RESULTS_DIR / "comparison_summary.json", all_results)

    print("\n=== FINAL COMPARISON (sorted by test ROC-AUC) ===")
    if len(summary):
        print(summary.to_string(index=False))
    print("\nSummary CSV:", summary_path)
    print("Detailed results:", RESULTS_DIR)
    print("Models:", MODELS_DIR)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
