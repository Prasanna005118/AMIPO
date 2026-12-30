#!/usr/bin/env python3
"""Matched next-location utility evaluation for AMIPO MATP-v3."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]

def load_frame(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pq.read_table(path).to_pandas()

def _nested_equal(a, b):
    """Compare scalar/list/tuple/ndarray Arrow values without ambiguous truth tests."""
    if isinstance(a, (list, tuple, np.ndarray)) or isinstance(b, (list, tuple, np.ndarray)):
        try:
            aa, bb = list(a), list(b)
        except TypeError:
            return False
        return len(aa) == len(bb) and all(_nested_equal(x, y) for x, y in zip(aa, bb))
    if a is None or b is None:
        return a is None and b is None
    try:
        eq = a == b
        return bool(eq) if np.isscalar(eq) else bool(np.all(eq))
    except (TypeError, ValueError):
        return False

def validate_alignment(base, protected, path):
    keys = ["unified_user_id", "platform", "split", "sequence_length", "record_ids"]
    if len(base) != len(protected):
        raise ValueError(f"{path}: row count mismatch ({len(base)} != {len(protected)})")
    for key in keys:
        for i, (a, b) in enumerate(zip(base[key], protected[key])):
            if not _nested_equal(a, b):
                raise ValueError(f"{path}: alignment mismatch in {key} at row {i}")
    for i, (a, b) in enumerate(zip(base.features, protected.features)):
        if len(a) != len(b) or any(len(x) != 8 for x in a) or any(len(x) != 8 for x in b):
            raise ValueError(f"{path}: feature shape mismatch at row {i}")

def windows(frame, history):
    X, y, users, platforms, target_ids = [], [], [], [], []
    for row in frame.itertuples(index=False):
        # Build event vectors individually. Some pandas/Arrow combinations
        # expose nested list columns as object arrays, for which a direct
        # np.asarray(..., dtype=float) can fail even when the vectors are valid.
        event_vectors = [np.asarray(v, dtype=np.float64).reshape(-1)
                         for v in row.features]
        ids = list(row.record_ids)
        if len(event_vectors) != len(ids):
            raise ValueError(f"Feature/record mismatch: {row.unified_user_id}")
        if len(event_vectors) <= history:
            continue
        bad_dims = sorted({len(v) for v in event_vectors if len(v) != 8})
        if bad_dims:
            raise ValueError(
                f"Expected 8 features per event for {row.unified_user_id}; "
                f"found dimensions {bad_dims}"
            )
        f = np.stack(event_vectors, axis=0)
        if not np.isfinite(f).all():
            raise ValueError(f"Non-finite features: {row.unified_user_id}")
        for j in range(history, len(f)):
            X.append(f[j-history:j].reshape(-1))
            y.append(f[j, :2])
            users.append(row.unified_user_id)
            platforms.append(row.platform)
            target_ids.append(ids[j])
    if not X:
        raise ValueError("No windows generated")
    return (np.asarray(X), np.asarray(y), np.asarray(users, dtype=object),
            np.asarray(platforms, dtype=object), np.asarray(target_ids, dtype=object))

def haversine(y, p):
    lat1, lon1, lat2, lon2 = map(np.radians, (y[:,0], y[:,1], p[:,0], p[:,1]))
    dlat, dlon = lat2-lat1, lon2-lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 6371.0088 * 2*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def evaluate(name, frame, history, alpha):
    X, y, users, platforms, target_ids = windows(frame, history)
    split_map = frame.set_index(["unified_user_id","platform"])["split"].to_dict()
    split = np.asarray([split_map[(u,p)] for u,p in zip(users,platforms)])
    tr, va, te = split=="train", split=="validation", split=="test"
    if not tr.any() or not va.any() or not te.any():
        raise ValueError(f"{name}: missing split windows")
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    err = haversine(y[te], pred)
    persistence = haversine(y[te], X[te, -8:-6])
    return {
        "arm": name, "history_events": history,
        "model": f"StandardScaler + Ridge(alpha={alpha})",
        "train_windows": int(tr.sum()), "validation_windows": int(va.sum()),
        "test_windows": int(te.sum()), "test_identities": int(len(set(users[te]))),
        "test_platforms": sorted(set(platforms[te].tolist())),
        "test_target_events": int(len(set(target_ids[te]))),
        "next_location_mae_km": float(err.mean()),
        "next_location_median_km": float(np.median(err)),
        "next_location_p90_km": float(np.quantile(err,.90)),
        "persistence_mae_km": float(persistence.mean()),
        "persistence_median_km": float(np.median(persistence)),
        "persistence_p90_km": float(np.quantile(persistence,.90)),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",type=Path,default=ROOT)
    ap.add_argument("--baseline",type=Path,default=Path("data/sequences/xsitetraj_gru.parquet"))
    ap.add_argument("--protected-root",type=Path,default=Path("results/protectors/research/temporal/matp_v3"))
    ap.add_argument("--output",type=Path,default=Path("results/evaluation/temporal_mobility_utility"))
    ap.add_argument("--history",type=int,default=5)
    ap.add_argument("--ridge-alpha",type=float,default=10.0)
    a=ap.parse_args()
    root=a.project_root.resolve()
    resolve=lambda p: p if p.is_absolute() else root/p
    base=load_frame(resolve(a.baseline))
    results=[evaluate("baseline",base,a.history,a.ridge_alpha)]
    for profile in ("mild","moderate","strong"):
        path=resolve(a.protected_root)/profile/"xsitetraj_matp_features.parquet"
        protected=load_frame(path)
        validate_alignment(base,protected,path)
        results.append(evaluate("matp_v3_"+profile,protected,a.history,a.ridge_alpha))
    for r in results[1:]:
        for k in ("train_windows","validation_windows","test_windows","test_target_events"):
            if r[k] != results[0][k]:
                raise ValueError(f"Window mismatch {r['arm']} {k}: {r[k]} != {results[0][k]}")
    b=results[0]["next_location_mae_km"]
    for r in results:
        r["mae_delta_vs_baseline_km"]=r["next_location_mae_km"]-b
        r["mae_ratio_vs_baseline"]=r["next_location_mae_km"]/b if b else None
    payload={
        "experiment":"AMIPO temporal MATP-v3 next-location utility",
        "status":"evaluated",
        "evaluation_unit":"next_event_location_prediction_window",
        "split_policy":"existing identity-disjoint train/validation/test split",
        "attacker_or_protector_rerun":False,
        "task":"predict next event latitude/longitude from the previous five events",
        "target":"next event latitude/longitude",
        "features":"flattened eight-dimensional vectors for preceding events",
        "model_policy":"independently fitted StandardScaler + Ridge per arm; fixed alpha; no test tuning",
        "distance_metric":"Haversine distance in kilometres",
        "limitations":[
            "Newly defined utility task, not a pre-existing benchmark.",
            "Measures next-location prediction, not all possible trajectory utility.",
            "Results are conditional on this dataset and its existing split.",
            "Persistence baseline included as a simple reference."
        ],
        "results":results
    }
    out=resolve(a.output); out.mkdir(parents=True,exist_ok=True)
    (out/"next_location_utility.json").write_text(json.dumps(payload,indent=2)+"\n")
    pd.DataFrame(results).to_csv(out/"next_location_utility.csv",index=False)
    print(json.dumps(payload,indent=2))
    print(f"\nSaved: {out/'next_location_utility.json'}")
    print(f"Saved: {out/'next_location_utility.csv'}")

if __name__=="__main__": main()
