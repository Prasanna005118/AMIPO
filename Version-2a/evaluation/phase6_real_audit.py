from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "phase6_real.json"


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path) if path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(path)



def sequence_matrix(value, label: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        try:
            arr = np.stack([
                np.asarray(event, dtype=np.float64)
                for event in value
            ], axis=0)
        except Exception as exc:
            raise ValueError(
                f"{label}: cannot decode nested sequence: {exc}"
            ) from exc

    if arr.size == 0:
        return np.empty((0, 0), dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(
            f"{label}: expected events x dimensions, got {arr.shape}"
        )

    if not np.isfinite(arr).all():
        raise ValueError(f"{label}: non-finite sequence values")

    if arr.shape[1] != 8:
        raise ValueError(
            f"{label}: expected 8 features, got {arr.shape[1]}"
        )

    return arr

def timestamp_ns(values, label: str) -> np.ndarray:
    dt = pd.to_datetime(list(values), utc=True, errors="coerce")
    if dt.isna().any():
        raise ValueError(f"{label}: invalid timestamp values")
    # DatetimeIndex.asi8 returns exact integer nanoseconds; do not use allclose.
    return np.asarray(dt.asi8, dtype=np.int64)


def numeric_comparison(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {"comparable": False, "reason": "shape_mismatch",
                "original_shape": list(a.shape), "protected_shape": list(b.shape)}
    if a.size == 0:
        return {"comparable": True, "values": 0}
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"comparable": False, "reason": "non_finite_values"}
    delta = b - a
    scale = float(np.std(a))
    nrmse = float(np.sqrt(np.mean(delta ** 2)) / (scale if scale > 1e-12 else 1.0))
    if np.std(a) > 1e-12 and np.std(b) > 1e-12:
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    else:
        corr = None
    return {"comparable": True, "values": int(a.size),
            "nrmse": nrmse, "correlation": corr,
            "mae": float(np.mean(np.abs(delta))),
            "max_abs_change": float(np.max(np.abs(delta)))}


def key_alignment(original: pd.DataFrame, protected: pd.DataFrame,
                  keys: list[str], fields: list[str]) -> dict:
    missing = [c for c in keys + fields if c not in original or c not in protected]
    if missing:
        return {"status": "invalid", "missing_columns": sorted(set(missing))}
    if original[keys].isna().any().any() or protected[keys].isna().any().any():
        return {"status": "invalid", "reason": "null_alignment_key"}
    if original.duplicated(keys).any() or protected.duplicated(keys).any():
        return {"status": "invalid", "reason": "duplicate_alignment_key"}
    a = original[keys + fields].copy()
    b = protected[keys + fields].copy()
    merged = a.merge(b, on=keys, how="outer", suffixes=("_original", "_protected"),
                     indicator=True, validate="one_to_one")
    if not (merged["_merge"] == "both").all():
        return {"status": "invalid", "reason": "key_population_mismatch",
                "left_only": int((merged["_merge"] == "left_only").sum()),
                "right_only": int((merged["_merge"] == "right_only").sum())}
    return {"status": "aligned", "rows": len(merged),
            "split_mismatches": int((merged.get("split_original") !=
                                      merged.get("split_protected")).sum())
            if "split_original" in merged else 0,
            "merged": merged}


def compare_sequence_column(original, protected, column: str, label: str) -> dict:
    if len(original) != len(protected):
        return {"status": "invalid", "reason": "row_count_mismatch"}
    dims, count, changed = None, 0, 0
    sqerr, abs_sum, abs_max = 0.0, 0.0, 0.0
    per_dim_a, per_dim_b = [], []
    shape_errors, nonfinite = 0, 0
    for i, (x, y) in enumerate(zip(original[column], protected[column])):
        try:
            a = sequence_matrix(x, f"{label}[{i}].original")
            b = sequence_matrix(y, f"{label}[{i}].protected")
        except ValueError as exc:
            nonfinite += 1
            continue
        if a.shape != b.shape:
            shape_errors += 1
            continue
        if a.size == 0:
            continue
        if dims is None:
            dims = a.shape[1]
            per_dim_a = [[] for _ in range(dims)]
            per_dim_b = [[] for _ in range(dims)]
        if a.shape[1] != dims:
            shape_errors += 1
            continue
        d = b - a
        count += a.size
        changed += int(np.any(d != 0))
        sqerr += float(np.sum(d * d))
        abs_sum += float(np.sum(np.abs(d)))
        abs_max = max(abs_max, float(np.max(np.abs(d))))
        for j in range(dims):
            per_dim_a[j].extend(a[:, j].tolist())
            per_dim_b[j].extend(b[:, j].tolist())
    per_dimension = []
    for j, (a, b) in enumerate(zip(per_dim_a, per_dim_b)):
        if not a:
            continue
        m = numeric_comparison(np.asarray(a), np.asarray(b))
        per_dimension.append({"dimension": j, **m})
    return {"status": "audited", "sequences": len(original),
            "valid_values": count, "changed_sequences": changed,
            "shape_errors": shape_errors, "invalid_sequences": nonfinite,
            "mean_absolute_change": abs_sum / count if count else None,
            "rmse": float(np.sqrt(sqerr / count)) if count else None,
            "max_absolute_change": abs_max,
            "per_dimension": per_dimension}


def audit_text(cfg):
    a, b = load_frame(ROOT / cfg["original"]), load_frame(ROOT / cfg["protected"])
    keys = cfg["keys"]
    fields = [cfg["column"]] + (["split"] if "split" in a and "split" in b else [])
    merged = a[keys + fields].merge(
        b[keys + fields], on=keys, suffixes=("_original", "_protected"),
        how="outer", indicator=True, validate="one_to_one")
    if not (merged["_merge"] == "both").all():
        raise ValueError("Stylometric text key population mismatch")
    x = merged[f'{cfg["column"]}_original'].fillna("").astype(str)
    y = merged[f'{cfg["column"]}_protected'].fillna("").astype(str)
    lengths_a, lengths_b = x.str.len(), y.str.len()
    return {"rows": len(merged),
            "splits_unchanged": bool((merged["split_original"] == merged["split_protected"]).all())
                if "split_original" in merged else None,
            "changed_fraction": float((x != y).mean()),
            "mean_original_chars": float(lengths_a.mean()),
            "mean_protected_chars": float(lengths_b.mean()),
            "mean_length_ratio": float((lengths_b / lengths_a.replace(0, np.nan)).mean()),
            "empty_original": int((lengths_a == 0).sum()),
            "empty_protected": int((lengths_b == 0).sum())}


def audit_metadata(cfg):
    a, b = load_frame(ROOT / cfg["original"]), load_frame(ROOT / cfg["protected"])
    keys = cfg["keys"]
    if a[keys].duplicated().any() or b[keys].duplicated().any():
        raise ValueError("Metadata pair_id is not unique")
    m = a.merge(b, on=keys, suffixes=("_original", "_protected"),
                how="outer", indicator=True, validate="one_to_one")
    if not (m["_merge"] == "both").all():
        raise ValueError("Metadata pair population mismatch")
    labels_ok = bool((m["label_original"] == m["label_protected"]).all())
    splits_ok = bool((m["split_original"] == m["split_protected"]).all())
    rows = []
    for c in cfg["features"]:
        x = pd.to_numeric(m[f"{c}_original"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(m[f"{c}_protected"], errors="coerce").to_numpy(float)
        valid = np.isfinite(x) & np.isfinite(y)
        if not valid.any():
            continue
        rows.append({"feature": c, **numeric_comparison(x[valid], y[valid])})
    return {"rows": len(m), "labels_unchanged": labels_ok,
            "splits_unchanged": splits_ok, "feature_count": len(rows),
            "mean_nrmse": float(np.nanmean([r["nrmse"] for r in rows if r.get("nrmse") is not None])),
            "features": rows,
            "dp_note": "This artifact audit does not establish a formal end-to-end DP guarantee. Per-field epsilon composition, adjacency, privacy unit, bounds and categorical domain require separate verification."}


def audit_temporal(cfg):
    a, b = load_frame(ROOT / cfg["original"]), load_frame(ROOT / cfg["protected"])
    keys = cfg["keys"]
    m = a[keys + ["timestamps", "sequence_length"]].merge(
        b[keys + ["timestamps", "sequence_length"]], on=keys,
        suffixes=("_original", "_protected"), how="outer",
        indicator=True, validate="one_to_one")
    if not (m["_merge"] == "both").all():
        raise ValueError("Temporal sequence population mismatch")
    displacements, interval_mae, order_violations = [], [], 0
    changed, count, invalid = 0, 0, 0
    for i, row in m.iterrows():
        try:
            x = timestamp_ns(row.timestamps_original, f"original[{i}]")
            y = timestamp_ns(row.timestamps_protected, f"protected[{i}]")
        except Exception:
            invalid += 1
            continue
        if len(x) != len(y):
            invalid += 1
            continue
        if len(x) == 0:
            continue
        d = y.astype(np.float64) - x.astype(np.float64)
        changed += int(np.any(d != 0))
        count += len(x)
        displacements.extend((np.abs(d) / 1e9).tolist())
        order_violations += int(np.sum(np.diff(y) < 0) > 0)
        if len(x) > 1:
            dx = np.diff(x).astype(np.float64) / 1e9
            dy = np.diff(y).astype(np.float64) / 1e9
            interval_mae.extend(np.abs(dy - dx).tolist())
    return {"sequences": len(m), "timestamp_values": count,
            "changed_sequences": changed, "invalid_sequences": invalid,
            "order_violating_sequences": order_violations,
            "mean_absolute_timestamp_displacement_seconds": float(np.mean(displacements)) if displacements else None,
            "p95_absolute_timestamp_displacement_seconds": float(np.quantile(displacements, .95)) if displacements else None,
            "mean_absolute_inter_event_change_seconds": float(np.mean(interval_mae)) if interval_mae else None,
            "note": "Timestamp equality is checked exactly in integer nanoseconds; no floating-point allclose tolerance is used."}


def audit_sequence_features(cfg):
    a, b = load_frame(ROOT / cfg["original"]), load_frame(ROOT / cfg["protected"])
    keys = cfg["keys"]
    m = a[keys + [cfg["column"], "sequence_length"]].merge(
        b[keys + [cfg["column"], "sequence_length"]], on=keys,
        suffixes=("_original", "_protected"), how="outer",
        indicator=True, validate="one_to_one")
    if not (m["_merge"] == "both").all():
        raise ValueError("Behavioural sequence population mismatch")
    if not (m.sequence_length_original == m.sequence_length_protected).all():
        raise ValueError("Behavioural sequence lengths changed")
    left = m.rename(columns={f'{cfg["column"]}_original': cfg["column"]})
    right = m.rename(columns={f'{cfg["column"]}_protected': cfg["column"]})
    result = compare_sequence_column(left, right, cfg["column"], "behavioural")
    result["splits_unchanged"] = bool(
        (m["split_original"] == m["split_protected"]).all()
    ) if "split_original" in m else None
    return result


def audit_pair_repr(cfg):
    original = load_frame(ROOT / cfg["original"])
    protected = load_frame(ROOT / cfg["protected"])
    keys = cfg["keys"]
    invariant = ["split", "label"]
    m = original[keys + invariant].merge(
        protected[keys + invariant], on=keys,
        suffixes=("_original", "_protected"), how="outer",
        indicator=True, validate="one_to_one")
    if not (m["_merge"] == "both").all():
        raise ValueError("Cross-platform pair population mismatch")
    label_ok = bool((m.label_original == m.label_protected).all())
    split_ok = bool((m.split_original == m.split_protected).all())
    a_cols = sorted(c for c in protected if c.startswith("a_repr_"))
    b_cols = sorted(c for c in protected if c.startswith("b_repr_"))
    if len(a_cols) != len(b_cols) or not a_cols:
        raise ValueError("Protected pair representation columns are incomplete")
    A = protected[a_cols].to_numpy(float)
    B = protected[b_cols].to_numpy(float)
    return {"pairs": len(protected), "labels_unchanged": label_ok,
            "splits_unchanged": split_ok, "representation_dim": len(a_cols),
            "finite_endpoint_values": bool(np.isfinite(A).all() and np.isfinite(B).all()),
            "mean_endpoint_norm": float(np.mean(np.r_[np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)])),
            "mean_pair_distance": float(np.mean(np.linalg.norm(A-B, axis=1))),
            "platform_pair_counts": {str(k): int(v) for k, v in protected.platform_pair.value_counts().items()},
            "note": "Original raw endpoint feature dimensions differ from learned protected embedding dimensions. Direct per-column NRMSE is invalid; use same-split downstream pair attacker and ranking/verification utility."}


def audit_embedding(cfg):
    original = load_frame(ROOT / cfg["original"])
    protected = load_frame(ROOT / cfg["protected"])
    keys = cfg["keys"]
    fields = ["split"] if "split" in original and "split" in protected else []
    m = original[keys + fields].merge(protected[keys + fields], on=keys,
                                     suffixes=("_original", "_protected"),
                                     how="outer", indicator=True, validate="one_to_one")
    if not (m["_merge"] == "both").all():
        raise ValueError("Embedding key population mismatch")
    cols = sorted(c for c in protected if c.startswith(cfg["prefix"]))
    X = protected[cols].to_numpy(float)
    return {"rows": len(protected),
            "splits_unchanged": bool((m["split_original"] == m["split_protected"]).all())
                if "split_original" in m else None,
            "dimensions": len(cols),
            "finite": bool(np.isfinite(X).all()),
            "mean_vector_norm": float(np.mean(np.linalg.norm(X, axis=1))),
            "mean_dimension_std": float(np.mean(X.std(axis=0))),
            "split_counts": {str(k): int(v) for k, v in protected.split.value_counts().items()},
            "note": "A learned embedding is not column-aligned with raw modality features. Utility must be evaluated using a downstream task on held-out identities."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--output", default="results/evaluation/phase6/real_artifact_audit.json")
    args = ap.parse_args()
    cp = Path(args.config)
    if not cp.is_absolute():
        cp = ROOT / cp
    cfg = json.loads(cp.read_text())
    results = {}
    for name, item in cfg.items():
        try:
            fn = {
                "stylometric": audit_text,
                "metadata": audit_metadata,
                "temporal": audit_temporal,
                "behavioral": audit_sequence_features,
                "cross_platform": audit_pair_repr,
                "multimodal": audit_embedding,
            }[name]
            results[name] = {"status": "audited", "result": fn(item)}
        except Exception as exc:
            results[name] = {"status": "invalid", "error": repr(exc)}
    output = ROOT / args.output
    if not output.is_absolute():
        output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "real_data_integrity_and_descriptive_utility",
        "source_config": str(cp),
        "warning": "This audit does not measure attacker leakage, downstream utility, formal DP, or ILI.",
        "results": results,
    }
    output.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({"output": str(output), "statuses": {
        k: v["status"] for k, v in results.items()
    }}, indent=2))
    if any(v["status"] != "audited" for v in results.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
