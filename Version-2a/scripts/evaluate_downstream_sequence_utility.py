#!/usr/bin/env python3
"""Task-aligned downstream utility benchmark for AMIPO XSiteTraj sequences.

Compares original and protected sequence representations on two non-identity
tasks while keeping the original next-event targets and identity-disjoint split:
1) next-event location prediction (Haversine MAE, km)
2) next-event time-of-day prediction (4-class macro-F1 / balanced accuracy)

Protected models are trained on protected TRAIN inputs but always predict the
original, unprotected next-event target. No protector or privacy attacker is run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["unified_user_id", "platform", "split", "sequence_length", "record_ids"]
FEATURES = 8
TIME_LABELS = ["night", "morning", "afternoon", "evening"]


def nested_equal(a, b):
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        try:
            aa, bb = list(a), list(b)
        except TypeError:
            return False
        return len(aa) == len(bb) and all(nested_equal(x, y) for x, y in zip(aa, bb))
    if a is None or b is None:
        return a is None and b is None
    try:
        v = a == b
        return bool(v) if np.isscalar(v) else bool(np.all(v))
    except (TypeError, ValueError):
        return False


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path).sort_values(
        ["unified_user_id", "platform"], kind="stable"
    ).reset_index(drop=True)


def as_feature_matrix(value, context: str) -> np.ndarray:
    """Convert Arrow/Parquet nested feature arrays into a dense (events, 8) matrix."""
    try:
        rows = list(value)
    except TypeError as exc:
        raise ValueError(f"{context}: features are not an event sequence") from exc
    if not rows:
        return np.empty((0, FEATURES), dtype=np.float64)
    converted = []
    for event_index, row in enumerate(rows):
        event = np.asarray(row, dtype=np.float64).reshape(-1)
        if event.size != FEATURES:
            raise ValueError(
                f"{context}: event {event_index} has {event.size} features; expected {FEATURES}"
            )
        converted.append(event)
    try:
        matrix = np.stack(converted, axis=0)
    except ValueError as exc:
        raise ValueError(f"{context}: inconsistent event feature dimensions") from exc
    if matrix.ndim != 2 or matrix.shape[1] != FEATURES:
        raise ValueError(f"{context}: invalid feature matrix shape {matrix.shape}")
    return matrix


def align(base: pd.DataFrame, arm: pd.DataFrame, name: str) -> None:
    if len(base) != len(arm):
        raise ValueError(f"{name}: row count differs from baseline")
    for key in KEYS:
        for i, (a, b) in enumerate(zip(base[key], arm[key])):
            if not nested_equal(a, b):
                raise ValueError(f"{name}: {key} mismatch at row {i}")
    for i, (a, b) in enumerate(zip(base.features, arm.features)):
        aa = as_feature_matrix(a, f"baseline row {i}")
        bb = as_feature_matrix(b, f"{name} row {i}")
        if aa.shape != bb.shape:
            raise ValueError(f"{name}: feature shape mismatch at row {i}: {aa.shape}/{bb.shape}")
        if not np.isfinite(bb).all():
            raise ValueError(f"{name}: non-finite protected features at row {i}")


def build_windows(base: pd.DataFrame, arm: pd.DataFrame, history: int):
    xs, yloc, ytime, users, splits, platforms = [], [], [], [], [], []
    for br, pr in zip(base.itertuples(index=False), arm.itertuples(index=False)):
        bf = as_feature_matrix(br.features, f"baseline identity={br.unified_user_id}")
        pf = as_feature_matrix(pr.features, f"protected identity={br.unified_user_id}")
        if bf.ndim != 2 or pf.shape != bf.shape or bf.shape[1] != FEATURES:
            raise ValueError(f"Invalid sequence shape for identity={br.unified_user_id}")
        if len(bf) <= history:
            continue
        for j in range(history, len(bf)):
            hist = pf[j-history:j]
            target = bf[j]  # always the original, unprotected ground-truth target
            if not np.isfinite(hist).all() or not np.isfinite(target).all():
                continue
            xs.append(hist.reshape(-1))
            yloc.append(target[:2])
            angle = np.arctan2(target[2], target[3]) % (2 * np.pi)
            hour = angle * 24.0 / (2 * np.pi)
            ytime.append(int(hour // 6) % 4)
            users.append(str(br.unified_user_id))
            splits.append(str(br.split))
            platforms.append(str(br.platform))
    return (np.asarray(xs, dtype=np.float64), np.asarray(yloc, dtype=np.float64),
            np.asarray(ytime, dtype=int), np.asarray(users, dtype=object),
            np.asarray(splits, dtype=object), np.asarray(platforms, dtype=object))


def haversine(y, p):
    lat1, lon1, lat2, lon2 = map(np.radians, (y[:, 0], y[:, 1], p[:, 0], p[:, 1]))
    dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def user_confusions(users, y, pred, labels=4):
    out = {}
    for uid in np.unique(users):
        m = users == uid
        out[uid] = confusion_matrix(y[m], pred[m], labels=np.arange(labels))
    return out


def macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn
    vals = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(vals.mean())


def balanced_acc_from_cm(cm):
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=1)
    vals = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = denom > 0
    return float(vals[present].mean()) if present.any() else float("nan")


def paired_cluster_bootstrap(base_errors, arm_errors, base_cm, arm_cm, seed, reps):
    ids = sorted(set(base_errors) & set(arm_errors) & set(base_cm) & set(arm_cm))
    if len(ids) < 2:
        return {"test_identity_clusters": len(ids), "replicates": 0}
    rng = np.random.default_rng(seed)
    loc_delta, f1_delta, bal_delta = [], [], []
    for _ in range(reps):
        chosen = rng.integers(0, len(ids), size=len(ids))
        sampled = [ids[i] for i in chosen]
        bmae = np.mean([base_errors[u] for u in sampled])
        amae = np.mean([arm_errors[u] for u in sampled])
        bcm = np.sum([base_cm[u] for u in sampled], axis=0)
        acm = np.sum([arm_cm[u] for u in sampled], axis=0)
        loc_delta.append(amae - bmae)
        f1_delta.append(macro_f1_from_cm(acm) - macro_f1_from_cm(bcm))
        bal_delta.append(balanced_acc_from_cm(acm) - balanced_acc_from_cm(bcm))
    def ci(x):
        return [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
    return {
        "test_identity_clusters": len(ids),
        "replicates": reps,
        "location_mae_delta_km_protected_minus_original_user_macro": float(np.mean(loc_delta)),
        "location_mae_delta_95pct_cluster_bootstrap_ci": ci(loc_delta),
        "time_macro_f1_delta_protected_minus_original": float(np.mean(f1_delta)),
        "time_macro_f1_delta_95pct_cluster_bootstrap_ci": ci(f1_delta),
        "time_balanced_accuracy_delta_protected_minus_original": float(np.mean(bal_delta)),
        "time_balanced_accuracy_delta_95pct_cluster_bootstrap_ci": ci(bal_delta),
    }


def evaluate_arm(name, base, arm, history, alpha, seed, bootstrap_reps):
    X, yloc, ytime, users, splits, platforms = build_windows(base, arm, history)
    tr, va, te = splits == "train", splits == "validation", splits == "test"
    if not tr.any() or not va.any() or not te.any():
        raise ValueError(f"{name}: missing train/validation/test windows")
    if len(np.unique(ytime[tr])) < 2:
        raise ValueError(f"{name}: fewer than two time-of-day classes in training targets")

    loc_model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    loc_model.fit(X[tr], yloc[tr])
    loc_pred = loc_model.predict(X[te])
    loc_err = haversine(yloc[te], loc_pred)

    time_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    )
    time_model.fit(X[tr], ytime[tr])
    time_pred = time_model.predict(X[te])

    test_users = users[te]
    per_user_loc = {
        uid: float(np.mean(loc_err[test_users == uid]))
        for uid in np.unique(test_users)
    }
    cms = user_confusions(test_users, ytime[te], time_pred)
    result = {
        "arm": name,
        "history_events": history,
        "location_model": f"StandardScaler + Ridge(alpha={alpha})",
        "time_model": "StandardScaler + class-weighted LogisticRegression",
        "train_windows": int(tr.sum()),
        "validation_windows": int(va.sum()),
        "test_windows": int(te.sum()),
        "test_identities": int(len(set(test_users))),
        "test_platforms": sorted(set(platforms[te].tolist())),
        "next_location_mae_km": float(np.mean(loc_err)),
        "next_location_median_km": float(np.median(loc_err)),
        "next_location_p90_km": float(np.quantile(loc_err, .90)),
        "next_time_accuracy": float(accuracy_score(ytime[te], time_pred)),
        "next_time_balanced_accuracy": float(balanced_accuracy_score(ytime[te], time_pred)),
        "next_time_macro_f1": float(f1_score(ytime[te], time_pred, average="macro", zero_division=0)),
        "next_time_class_support": {
            TIME_LABELS[i]: int(np.sum(ytime[te] == i)) for i in range(4)
        },
        "_per_user_location_mae": per_user_loc,
        "_per_user_time_confusion": cms,
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=ROOT)
    ap.add_argument("--baseline", type=Path, default=Path("data/sequences/xsitetraj_gru.parquet"))
    ap.add_argument("--behavioral", type=Path, default=Path("results/protectors/research/behavioral/xsitetraj_gru_behavioral_protected.parquet"))
    ap.add_argument("--matp-root", type=Path, default=Path("results/protectors/research/temporal/matp_v3"))
    ap.add_argument("--history", type=int, default=5)
    ap.add_argument("--ridge-alpha", type=float, default=10.0)
    ap.add_argument("--bootstrap-reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--output", type=Path, default=Path("results/evaluation/downstream_sequence_utility"))
    args = ap.parse_args()
    root = args.project_root.resolve()
    resolve = lambda p: p if p.is_absolute() else root / p

    baseline = load(resolve(args.baseline))
    arms = {"original": baseline, "behavioral_protected": load(resolve(args.behavioral))}
    for profile in ("mild", "moderate", "strong"):
        arms[f"matp_v3_{profile}"] = load(resolve(args.matp_root) / profile / "xsitetraj_matp_features.parquet")

    for name, frame in arms.items():
        if name != "original":
            align(baseline, frame, name)

    results = {}
    for name, frame in arms.items():
        results[name] = evaluate_arm(name, baseline, frame, args.history,
                                     args.ridge_alpha, args.seed, args.bootstrap_reps)

    original = results["original"]
    for name, r in results.items():
        if name == "original":
            r["location_mae_ratio_vs_original"] = 1.0
            r["time_macro_f1_retention_vs_original"] = 1.0
            continue
        r["location_mae_ratio_vs_original"] = r["next_location_mae_km"] / original["next_location_mae_km"]
        r["time_macro_f1_retention_vs_original"] = (
            r["next_time_macro_f1"] / original["next_time_macro_f1"]
            if original["next_time_macro_f1"] else None
        )
        r["paired_identity_cluster_bootstrap"] = paired_cluster_bootstrap(
            original["_per_user_location_mae"], r["_per_user_location_mae"],
            original["_per_user_time_confusion"], r["_per_user_time_confusion"],
            args.seed, args.bootstrap_reps
        )

    clean = {}
    for name, r in results.items():
        clean[name] = {k: v for k, v in r.items()
                       if not k.startswith("_")}
    payload = {
        "experiment": "AMIPO task-aligned XSiteTraj sequence utility",
        "status": "evaluated",
        "tasks": {
            "next_location": "predict original next-event latitude/longitude from the preceding five protected/original events; Haversine error in km",
            "next_time_of_day": "predict original next-event time-of-day bucket (night/morning/afternoon/evening) from preceding five protected/original events",
        },
        "target_policy": "All arms use original unprotected next-event targets; protected arms train only on protected history inputs. This measures preservation of the original downstream task.",
        "split_policy": "existing identity-disjoint train/validation/test split; verified row and record alignment",
        "model_policy": "models fitted independently per arm on train only; fixed hyperparameters; no test tuning",
        "uncertainty": "paired bootstrap over test identity clusters, not event rows",
        "limitations": [
            "The benchmark evaluates two sequence tasks, not every possible temporal or behavioural application.",
            "The results are conditional on XSiteTraj and its existing split.",
            "Repeated windows within an identity are treated as a cluster for uncertainty.",
            "The task models are independently fitted per arm; this is adaptive downstream utility, not frozen-model compatibility.",
        ],
        "results": clean,
    }
    out = resolve(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "downstream_sequence_utility.json").write_text(json.dumps(payload, indent=2) + "\n")
    rows = []
    for name, r in clean.items():
        rows.append({k: v for k, v in r.items() if k != "paired_identity_cluster_bootstrap"})
    pd.DataFrame(rows).to_csv(out / "downstream_sequence_utility.csv", index=False)
    print(json.dumps(payload, indent=2))
    print(f"\nSaved: {out / 'downstream_sequence_utility.json'}")
    print(f"Saved: {out / 'downstream_sequence_utility.csv'}")


if __name__ == "__main__":
    main()
