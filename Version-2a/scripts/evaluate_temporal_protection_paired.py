#!/usr/bin/env python3
"""Optimized paired temporal fingerprint evaluation for AMIPO."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import energy_distance, ks_2samp, wasserstein_distance

KEYS = ["unified_user_id", "platform", "split"]
PLATFORMS = ("facebook", "foursquare", "twitter")
METHODS = ("ks", "wasserstein", "energy", "hour_js", "weekday_js", "rank_fusion")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--original", required=True)
    p.add_argument("--protected", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--min-events", type=int, default=10)
    p.add_argument("--max-identities", type=int, default=0,
                   help="Quick smoke-test cap per split; 0 evaluates all identities.")
    return p.parse_args()


def load_df(path):
    df = pd.read_parquet(path)
    missing = set(KEYS + ["timestamps"]) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    for c in KEYS:
        df[c] = df[c].astype(str)
    if df.duplicated(KEYS).any():
        raise ValueError(f"{path}: duplicate identity/platform/split rows")
    return df


def to_seconds(values, flags=None):
    if values is None:
        return np.empty(0, dtype=np.float64)
    try:
        if pd.isna(values):
            return np.empty(0, dtype=np.float64)
    except (TypeError, ValueError):
        pass
    vals = list(values) if isinstance(values, (list, tuple, np.ndarray, pd.Series)) else [values]
    parsed = pd.to_datetime(pd.Series(vals), utc=True, errors="coerce")
    valid = parsed.notna().to_numpy(copy=True)
    if flags is not None:
        try:
            f = np.asarray(list(flags), dtype=bool)
            if f.size == valid.size:
                valid &= ~f
        except (TypeError, ValueError):
            pass
    sec = parsed.dt.as_unit("ns").astype("int64").to_numpy(dtype=np.float64) / 1e9
    return np.sort(sec[valid & np.isfinite(sec)])


def profiles_from_df(df, min_events):
    profiles = {}
    for row in df.itertuples(index=False, name=None):
        # Resolve columns by position once per row through the dataframe schema.
        rec = dict(zip(df.columns, row))
        key = tuple(str(rec[k]) for k in KEYS)
        ts = to_seconds(rec["timestamps"], rec.get("timestamp_flags"))
        if len(ts) < min_events:
            continue
        gaps = np.diff(ts)
        gaps = np.log1p(gaps[np.isfinite(gaps) & (gaps > 0)])
        if not len(gaps):
            continue
        dt = pd.to_datetime(ts, unit="s", utc=True)
        hours = np.bincount(dt.hour.to_numpy(), minlength=24).astype(float)
        weekdays = np.bincount(dt.day_of_week.to_numpy(), minlength=7).astype(float)
        hours /= hours.sum()
        weekdays /= weekdays.sum()
        profiles[key] = {"gaps": gaps, "hours": hours, "weekdays": weekdays}
    return profiles


def check_pair(a, b):
    ai, bi = a.set_index(KEYS).sort_index(), b.set_index(KEYS).sort_index()
    if not ai.index.equals(bi.index):
        raise ValueError(
            f"Row-key mismatch: original-only={len(ai.index.difference(bi.index))}, "
            f"protected-only={len(bi.index.difference(ai.index))}"
        )
    checks = {}
    for col in ("sequence_length", "record_ids", "timestamp_flags"):
        if col not in ai.columns or col not in bi.columns:
            continue
        mismatch = 0
        for key in ai.index:
            x, y = ai.at[key, col], bi.at[key, col]
            try:
                same = np.array_equal(np.asarray(x, dtype=object),
                                      np.asarray(y, dtype=object), equal_nan=True)
            except (TypeError, ValueError):
                same = np.array_equal(np.asarray(x, dtype=object),
                                      np.asarray(y, dtype=object))
            mismatch += not same
        checks[col] = int(mismatch)
    if any(checks.values()):
        raise ValueError(f"Non-timestamp fields changed: {checks}")
    return checks


def add_shared_gap_grid(op, pp, bins=64):
    chunks = [v["gaps"] for (uid, plat, split), v in op.items()
              if split == "train" and len(v["gaps"])]
    if not chunks:
        raise ValueError("No original training profiles for shared gap grid.")
    x = np.concatenate(chunks)
    lo, hi = np.quantile(x, [0.001, 0.999])
    if hi <= lo:
        hi = lo + 1e-6
    edges = np.linspace(lo, hi, bins + 1)
    for collection in (op, pp):
        for p in collection.values():
            h, _ = np.histogram(p["gaps"], bins=edges)
            cdf = np.cumsum(h, dtype=float)
            if cdf.size and cdf[-1]:
                cdf /= cdf[-1]
            p["cdf"] = cdf


def pair_distances(q, c):
    return np.array([
        ks_2samp(q["gaps"], c["gaps"]).statistic,
        wasserstein_distance(q["gaps"], c["gaps"]),
        energy_distance(q["gaps"], c["gaps"]),
        jensenshannon(q["hours"], c["hours"], base=2) ** 2,
        jensenshannon(q["weekdays"], c["weekdays"], base=2) ** 2,
    ], dtype=float)


def ordinal_ranks(scores):
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    return ranks / max(len(scores), 1)


def rank_methods(query, candidate_ids, target_profiles):
    # One expensive distance computation per query/candidate pair.
    matrix = np.vstack([pair_distances(query, target_profiles[cid])
                        for cid in candidate_ids])
    component_ranks = [ordinal_ranks(matrix[:, j]) for j in range(5)]
    rank_matrix = np.column_stack(component_ranks)
    rank_matrix = np.column_stack([rank_matrix, rank_matrix.mean(axis=1)])
    return [np.argsort(rank_matrix[:, j], kind="mergesort") for j in range(6)]


def evaluate_direction(profiles, split, source, target, max_ids):
    src = {u for u, p, s in profiles if p == source and s == split}
    tgt = {u for u, p, s in profiles if p == target and s == split}
    ids = sorted(src & tgt)
    if max_ids:
        ids = ids[:max_ids]
    if len(ids) < 2:
        return []
    target_profiles = {u: profiles[(u, target, split)] for u in ids}
    records = []
    for qi, qid in enumerate(ids):
        rankings = rank_methods(profiles[(qid, source, split)], ids, target_profiles)
        for method, order in zip(METHODS, rankings):
            rank = int(np.flatnonzero(order == qi)[0]) + 1
            records.append({
                "split": split, "source_platform": source, "target_platform": target,
                "query_identity": qid, "method": method, "rank": rank,
                "p_at_1": int(rank == 1), "p_at_5": int(rank <= 5),
                "reciprocal_rank": 1.0 / rank, "average_precision": 1.0 / rank,
                "candidate_count": len(ids),
            })
    return records


def evaluate_arm(profiles, arm, max_ids):
    rows = []
    for split in ("validation", "test"):
        for source in PLATFORMS:
            for target in PLATFORMS:
                if source == target:
                    continue
                part = evaluate_direction(profiles, split, source, target, max_ids)
                for r in part:
                    r["arm"] = arm
                rows.extend(part)
    return pd.DataFrame(rows)


def summary(df, split):
    d = df[df.split == split]
    out = {}
    for method, g in d.groupby("method"):
        out[method] = {
            "queries": int(len(g)), "p_at_1": float(g.p_at_1.mean()),
            "p_at_5": float(g.p_at_5.mean()), "map": float(g.average_precision.mean()),
            "mrr": float(g.reciprocal_rank.mean()),
        }
    return out


def select_method(metrics):
    if not metrics:
        raise ValueError("No validation metrics available.")
    return max(metrics, key=lambda m: (
        metrics[m]["p_at_1"], metrics[m]["map"], metrics[m]["p_at_5"], m
    ))


def timestamp_displacement(a, b):
    left, right = {}, {}
    for df, dest in ((a, left), (b, right)):
        for _, r in df.iterrows():
            key = tuple(str(r[k]) for k in KEYS)
            dest[key] = to_seconds(r["timestamps"], r.get("timestamp_flags"))
    diffs, matched = [], 0
    for key in left.keys() & right.keys():
        x, y = left[key], right[key]
        if len(x) == len(y) and len(x):
            diffs.extend(np.abs(x - y))
            matched += 1
    if not diffs:
        return {"matched_sequences": matched, "note": "No equal-length timestamp arrays."}
    x = np.asarray(diffs)
    return {
        "matched_sequences": matched, "timestamp_count": len(x),
        "mean_absolute_seconds": float(x.mean()),
        "median_absolute_seconds": float(np.median(x)),
        "p95_absolute_seconds": float(np.quantile(x, .95)),
    }


def main():
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    original = load_df(args.original)
    protected = load_df(args.protected)
    invariants = check_pair(original, protected)

    print("Building original profiles...", flush=True)
    op = profiles_from_df(original, args.min_events)
    print("Building protected profiles...", flush=True)
    pp = profiles_from_df(protected, args.min_events)
    common = set(op) & set(pp)
    op = {k: v for k, v in op.items() if k in common}
    pp = {k: v for k, v in pp.items() if k in common}
    if not common:
        raise ValueError("No common valid profiles.")
    add_shared_gap_grid(op, pp)

    print(f"Evaluating {len(common):,} paired profiles.", flush=True)
    print("Original arm...", flush=True)
    original_rows = evaluate_arm(op, "original", args.max_identities)
    print("Protected arm...", flush=True)
    protected_rows = evaluate_arm(pp, "protected", args.max_identities)
    if original_rows.empty or protected_rows.empty:
        raise ValueError("No results. Check platform labels and split names.")
    all_rows = pd.concat([original_rows, protected_rows], ignore_index=True)
    all_rows.to_csv(out / "temporal_paired_query_results.csv", index=False)

    ov, pv = summary(original_rows, "validation"), summary(protected_rows, "validation")
    ot, pt = summary(original_rows, "test"), summary(protected_rows, "test")
    om, pm = select_method(ov), select_method(pv)
    report = {
        "status": "PAIRED_EVALUATION_COMPLETE",
        "original_path": args.original, "protected_path": args.protected,
        "common_valid_profiles": len(common),
        "shared_gap_grid": "fit on original training profiles only",
        "candidate_policy": "same sorted identity intersection for both arms",
        "invariant_checks": invariants,
        "validation_selected_methods": {"original": om, "protected": pm},
        "test_metrics": {"original": ot, "protected": pt},
        "selected_method_test_comparison": {
            "original_validation_selected": {
                "method": om, "original": ot.get(om), "protected": pt.get(om)},
            "protected_validation_selected": {
                "method": pm, "original": ot.get(pm), "protected": pt.get(pm)},
        },
        "validation_metrics": {"original": ov, "protected": pv},
        "timestamp_displacement": timestamp_displacement(original, protected),
        "notes": [
            "Each query has one relevant identity, so MAP equals MRR.",
            "Five component distances are computed once per query/candidate pair and reused.",
            "Do not add these metrics to Phase 4 ILI until task and normalization compatibility are confirmed."
        ],
    }
    (out / "temporal_paired_report.json").write_text(json.dumps(report, indent=2))
    with (out / "temporal_paired_report.md").open("w") as f:
        f.write("# Paired temporal fingerprint evaluation\n\n")
        f.write(f"- Common valid profiles: {len(common)}\n")
        f.write(f"- Original validation-selected method: `{om}`\n")
        f.write(f"- Protected validation-selected method: `{pm}`\n\n")
        f.write("| Method | Original MAP/MRR | Protected MAP/MRR | Original P@1 | Protected P@1 |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for m in METHODS:
            a, b = ot.get(m), pt.get(m)
            if a and b:
                f.write(f"| {m} | {a['map']:.4f} | {b['map']:.4f} | {a['p_at_1']:.4f} | {b['p_at_1']:.4f} |\n")
        f.write("\nMAP equals MRR because each query has one relevant identity.\n")
        f.write("\nDo not merge these results into Phase 4 ILI until compatibility is verified.\n")

    print(f"Complete. Results saved to {out}", flush=True)
    print(f"Original validation-selected method: {om}", flush=True)
    print(f"Protected validation-selected method: {pm}", flush=True)
    if args.max_identities:
        print("WARNING: capped identity run; smoke test only, not final evidence.", flush=True)


if __name__ == "__main__":
    main()
