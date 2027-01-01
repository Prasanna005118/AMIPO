from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protectors.research.metadata_ldp import MetadataLDPProtector, MetadataLDPConfig
from protectors.research.temporal_correlated import (
    CorrelationAwareTemporalProtector,
    TemporalCorrelatedConfig,
)
from protectors.research.behavioral_sequence import (
    BehavioralSequenceProtector,
    BehavioralSequenceConfig,
)
from protectors.research.adversarial_multiclass import (
    AdversarialConfig,
    MultimodalAdversarialEncoder,
)
from protectors.research.identity_compartmentalization import run_experiments as ic_engine

OUT = ROOT / "results" / "protectors" / "research"


def read_frame(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {path}")


def save_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)


def feature_columns(frame, excluded):
    excluded = set(excluded)
    return [
        c for c in frame.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(frame[c])
    ]


def _is_missing_cell(value):
    if value is None:
        return True
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return True
    return False


def _sequence_to_2d(values, row_label):
    """Convert a parquet list/object cell to a strict finite events x features matrix."""
    if _is_missing_cell(values):
        return None

    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        arr = None

    if arr is not None and arr.size == 0:
        return np.empty((0, 0), dtype=np.float64)

    if arr is not None and arr.ndim == 2:
        matrix = arr
    elif arr is not None and arr.ndim == 1 and arr.dtype != object:
        raise ValueError(
            f"Sequence at row {row_label} is 1D (shape={arr.shape}); expected events x features."
        )
    else:
        try:
            events = [np.asarray(event, dtype=np.float64).reshape(-1) for event in values]
            if not events:
                return np.empty((0, 0), dtype=np.float64)
            widths = {event.size for event in events}
            if len(widths) != 1:
                raise ValueError(f"ragged event widths {sorted(widths)}")
            matrix = np.stack(events, axis=0)
        except Exception as exc:
            raise ValueError(
                f"Cannot decode behavioural sequence at row {row_label}: {exc}"
            ) from exc

    if matrix.ndim != 2:
        raise ValueError(
            f"Sequence at row {row_label} has shape {matrix.shape}; expected 2D."
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"Sequence at row {row_label} contains NaN or infinite values.")
    return matrix


def run_text(cfg):
    """
    Run the current FA-SP v3 workflow.

    FA-SP v3 is a review-driven pipeline: approved replacements are read from
    its existing candidate_review.csv and preserved between runs. The standalone
    script owns its vulnerability estimation, review, audit, and output files.
    """
    script = ROOT / "scripts" / "run_fasp_v3.py"
    if not script.exists():
        raise FileNotFoundError(
            f"FA-SP v3 runner not found: {script}. "
            "Keep the existing scripts/run_fasp_v3.py alongside this runner."
        )

    text_cfg = cfg.get("text", {})
    column = text_cfg.get("column")
    if column != "bio":
        raise ValueError(
            f"FA-SP v3 currently operates on the 'bio' column; configured column={column!r}. "
            "Refusing to silently ignore text configuration."
        )
    params = text_cfg.get("params", {})
    unsupported = {k: v for k, v in params.items()
                   if k != "seed" and bool(v)}
    if unsupported:
        raise ValueError(
            "FA-SP v3 does not implement these configured text transforms: "
            f"{sorted(unsupported)}. Set them false or implement a separately evaluated transform."
        )
    print("[TEXT] Delegating to scripts/run_fasp_v3.py with validated configuration", flush=True)
    previous_argv = sys.argv[:]
    try:
        sys.argv = [str(script), "--seed", str(int(params.get("seed", 42))),
                    "--text-column", column, "--input", str(cfg["paths"]["linksocial_profiles"])]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = previous_argv

    manifest_path = OUT / "fasp_v3" / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"FA-SP v3 did not produce its expected manifest: {manifest_path}"
        )

    result = json.loads(manifest_path.read_text(encoding="utf-8"))
    result["runner"] = "scripts/run_fasp_v3.py"
    result["output"] = str(
        ROOT / result["output"]
        if not Path(result["output"]).is_absolute()
        else Path(result["output"])
    )
    return result


def run_metadata(cfg):
    src = cfg["paths"]["metadata"]
    df = read_frame(src)
    m = cfg["metadata"]
    pconf = MetadataLDPConfig(
        epsilon=m["epsilon"],
        seed=m.get("seed", 42),
        numeric_bounds={k: tuple(v) for k, v in m["numeric_bounds"].items()},
        numeric_columns=tuple(m["numeric_columns"]),
        categorical_columns=tuple(m.get("categorical_columns", [])),
        numeric_epsilon=m.get("numeric_epsilon"),
        categorical_epsilon=m.get("categorical_epsilon"),
    )
    protected = MetadataLDPProtector(pconf).transform(df)
    target = OUT / "metadata" / "metadata_v2_protected.csv"
    save_frame(protected, target)
    return {
        "output": str(target),
        "rows": len(df),
        "epsilon_numeric_per_field": pconf.numeric_epsilon or pconf.epsilon,
        "epsilon_categorical_per_field": pconf.categorical_epsilon or pconf.epsilon,
    }


def run_temporal(cfg):
    df = read_frame(cfg["paths"]["gru_sequences"])
    required = {"unified_user_id", "platform", "timestamps"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"GRU sequence file missing columns: {sorted(missing)}")

    p = cfg.get("temporal", {})
    protector = CorrelationAwareTemporalProtector(
        TemporalCorrelatedConfig(**p.get("params", {}))
    )
    output = df.copy(deep=True)
    changed_sequences = 0

    for idx, row in output.iterrows():
        values = row["timestamps"]
        if _is_missing_cell(values):
            continue

        ts = pd.to_datetime(list(values), utc=True, errors="coerce")
        valid = ts.notna()
        if valid.any():
            valid_series = pd.Series(
                ts[valid].to_numpy(), dtype="datetime64[ns, UTC]"
            )
            changed = protector.transform(valid_series)

            arr = list(ts)
            j = 0
            for k, ok in enumerate(valid):
                if ok:
                    arr[k] = changed.iloc[j]
                    j += 1

            output.at[idx, "timestamps"] = arr
            changed_sequences += 1

    target = OUT / "temporal" / "xsitetraj_gru_temporal_protected.parquet"
    save_frame(output, target)
    return {
        "output": str(target),
        "sequences": len(df),
        "sequences_perturbed": changed_sequences,
        "note": "AR(1) timestamp perturbation applied independently to each user-platform sequence.",
    }


def run_behavioral(cfg):
    df = read_frame(cfg["paths"]["gru_sequences"])
    if "features" not in df:
        raise KeyError("GRU sequence parquet must contain a 'features' column.")

    p = cfg.get("behavioral", {})
    protector = BehavioralSequenceProtector(
        BehavioralSequenceConfig(**p.get("params", {}))
    )
    bounds = p.get("dimension_bounds", {})
    out = df.copy(deep=True)
    transformed = 0
    empty = 0

    for idx, row in out.iterrows():
        arr = _sequence_to_2d(row["features"], idx)
        if arr is None:
            continue
        if arr.size == 0:
            empty += 1
            continue

        changed = protector.transform(arr)
        for dim, pair in bounds.items():
            d = int(dim)
            if d < 0 or d >= changed.shape[1]:
                raise ValueError(
                    f"Dimension bound index {d} outside sequence feature width {changed.shape[1]}"
                )
            changed[:, d] = np.clip(
                changed[:, d], float(pair[0]), float(pair[1])
            )

        out.at[idx, "features"] = changed.tolist()
        transformed += 1

    target = OUT / "behavioral" / "xsitetraj_gru_behavioral_protected.parquet"
    save_frame(out, target)

    widths = []
    for idx, value in out["features"].items():
        arr = _sequence_to_2d(value, idx)
        if arr is not None and arr.size:
            widths.append(arr.shape[1])
    if len(set(widths)) > 1:
        raise ValueError(
            f"Output contains inconsistent feature widths: {sorted(set(widths))}"
        )

    return {
        "output": str(target),
        "sequences": len(df),
        "sequences_transformed": transformed,
        "empty_sequences": empty,
        "dimensions": widths[0] if widths else 0,
        "note": "Moment-preserving feature perturbation; not differential privacy. Configure semantic bounds per dimension.",
    }


def run_cross_platform(cfg):
    """
    Apply the selected Unrestricted Identity Compartmentalization policy to
    LINKSOCIAL profiles and rebuild the matched pair-feature table.

    This replaces the previous adversarial-embedding cross-platform runner.
    Policy selection is not repeated here; the previously selected policy is
    applied unchanged to the original profiles and fixed pair/split artifacts.
    """
    profiles, pairs, features, lookup, feature_cols = ic_engine.prepare_data(ROOT)

    if len(pairs) != len(features) or not pairs["pair_id"].equals(features["pair_id"]):
        raise ValueError("LINKSOCIAL identity_pairs and pair_features are not row-aligned.")

    cross_cfg = cfg.get("cross_platform", {}).get("params", {})
    if not cross_cfg.get("policy_key"):
        raise ValueError(
            "cross_platform.params.policy_key must be explicitly configured. "
            "No IC policy is selected implicitly."
        )
    policy_key = str(cross_cfg["policy_key"])
    if len(policy_key) != len(ic_engine.PLATFORMS) * len(ic_engine.ATTRS):
        raise ValueError(
            f"Invalid IC policy key length {len(policy_key)}; "
            f"expected {len(ic_engine.PLATFORMS) * len(ic_engine.ATTRS)}."
        )
    if set(policy_key) - {"0", "1"}:
        raise ValueError("IC policy key must contain only 0 and 1.")

    policy = ic_engine.policy_from_bits([int(bit) for bit in policy_key])

    required_profile_cols = {"profile_file", "platform", *ic_engine.ATTRS}
    missing = required_profile_cols - set(profiles.columns)
    if missing:
        raise KeyError(
            f"LINKSOCIAL profiles missing IC fields: {sorted(missing)}"
        )

    unknown_platforms = (
        set(profiles["platform"].dropna().astype(str))
        - set(ic_engine.PLATFORMS)
    )
    if unknown_platforms:
        raise ValueError(
            f"Unrecognized LINKSOCIAL platforms for IC: {sorted(unknown_platforms)}"
        )

    # Create the human-readable protected profile artifact.
    protected_profiles = profiles.copy(deep=True)
    for platform in ic_engine.PLATFORMS:
        platform_mask = protected_profiles["platform"].astype(str).eq(platform)
        for attr in ic_engine.ATTRS:
            if not policy.disclosed(platform, attr):
                protected_profiles.loc[platform_mask, attr] = ""

    # Rebuild pair-level attacker features using the same masking semantics
    # as the IC experiment engine. This also suppresses derived bigram signals
    # whenever username or full_name is hidden on either endpoint.
    protected_numeric = ic_engine.feature_matrix(
        features, lookup, policy, feature_cols
    )
    metadata_cols = [c for c in features.columns if c in ic_engine.META]
    protected_pair_features = pd.concat(
        [
            features[metadata_cols].reset_index(drop=True),
            protected_numeric.reset_index(drop=True),
        ],
        axis=1,
    )

    out_dir = OUT / "cross_platform"
    profile_target = out_dir / "linksocial_profiles_ic_protected.parquet"
    pair_target = out_dir / "linksocial_pair_features_ic_protected.parquet"
    policy_target = out_dir / "identity_compartmentalization_policy.json"

    save_frame(protected_profiles, profile_target)
    save_frame(protected_pair_features, pair_target)
    policy_target.write_text(
        json.dumps(
            {
                "protector": "Unrestricted Identity Compartmentalization",
                "policy_key": policy_key,
                "platform_order": list(ic_engine.PLATFORMS),
                "attribute_order": list(ic_engine.ATTRS),
                "policy": policy.as_dict(),
                "selection": "Previously selected IC finalist; no policy search in this runner.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "profile_output": str(profile_target),
        "pair_feature_output": str(pair_target),
        "policy_output": str(policy_target),
        "profiles": len(protected_profiles),
        "pairs": len(protected_pair_features),
        "features": len(feature_cols),
        "policy_key": policy_key,
        "policy": policy.as_dict(),
        "note": "Applies the previously selected Unrestricted IC policy to LINKSOCIAL; fixed identities, pairs, labels, and splits are retained.",
    }


def _multimodal_blocks(frame, masks, config):
    """
    Build independently scaled modality inputs.
    Scaling parameters are fitted on training rows only.
    The same parameters are applied to every split.
    """
    blocks = config["modalities"]
    result, result_masks, dims = {}, {}, {}

    train = frame["split"].eq("train").to_numpy()
    if not train.any():
        raise ValueError("No training rows available for multimodal scaling.")

    for name, spec in blocks.items():
        cols = spec["columns"]
        missing = set(cols) - set(frame.columns)
        if missing:
            raise KeyError(
                f"Modality {name} missing columns: {sorted(missing)}"
            )

        x = frame[cols].apply(pd.to_numeric, errors="coerce")
        median = x.loc[train].median().fillna(0.0)
        x = x.fillna(median).fillna(0.0)

        train_x = x.loc[train]
        center = train_x.median()
        q25 = train_x.quantile(0.25)
        q75 = train_x.quantile(0.75)
        scale = q75 - q25

        fallback = train_x.std().replace(0, np.nan)
        scale = scale.where(scale > 1e-8, fallback)
        scale = scale.fillna(1.0).replace(0, 1.0)

        scaled = ((x - center) / scale).clip(lower=-10.0, upper=10.0)
        result[name] = scaled.to_numpy(dtype=np.float32)

        mask_col = spec.get("mask_column")
        if mask_col and mask_col in masks.columns:
            result_masks[name] = masks[mask_col].astype(bool).to_numpy()
        else:
            result_masks[name] = np.ones(len(frame), dtype=bool)

        dims[name] = len(cols)

    return result, result_masks, dims


def run_multimodal(cfg):
    src = cfg["paths"]["multimodal_features"]
    mask_src = cfg["paths"]["modality_masks"]
    df, masks = read_frame(src), read_frame(mask_src)

    keys = ["unified_user_id", "platform"]
    if not set(keys).issubset(df.columns) or not set(keys).issubset(masks.columns):
        raise KeyError(
            "Multimodal feature/mask files need unified_user_id and platform."
        )

    merged = df.merge(
        masks, on=keys, how="left", validate="one_to_one",
        suffixes=("", "_mask")
    )
    mcfg = cfg["multimodal"]
    modalities, modality_masks, dims = _multimodal_blocks(
        merged, masks=merged, config=mcfg
    )

    train = merged["split"].eq("train")
    first = next(iter(modalities.values()))
    ac = AdversarialConfig(
        input_dim=first.shape[1], **mcfg.get("params", {})
    )
    model = MultimodalAdversarialEncoder(dims, ac)
    model.fit(
        {k: v[train.to_numpy()] for k, v in modalities.items()},
        {k: v[train.to_numpy()] for k, v in modality_masks.items()},
        merged.loc[train, "platform"].astype(str),
        merged.loc[train, "unified_user_id"].astype(str),
    )
    z = model.transform(modalities, modality_masks)

    out = merged[keys + ["split"]].copy()
    out = pd.concat(
        [
            out.reset_index(drop=True),
            pd.DataFrame(
                z,
                columns=[f"protected_multimodal_{i:02d}" for i in range(z.shape[1])]
            ),
        ],
        axis=1,
    )

    target = OUT / "multimodal" / "xsitetraj_multimodal_representations_protected.parquet"
    save_frame(out, target)

    for name, values in modalities.items():
        train_values = values[train.to_numpy()]
        print(
            f"[MULTIMODAL INPUT] {name}: "
            f"shape={values.shape}, "
            f"train_mean={train_values.mean():.4f}, "
            f"train_std={train_values.std():.4f}, "
            f"min={values.min():.4f}, "
            f"max={values.max():.4f}, "
            f"finite={np.isfinite(values).all()}",
            flush=True,
        )

    return {
        "output": str(target),
        "rows": len(out),
        "modality_dims": dims,
        "note": "Availability masks are used in fusion; identity_links/evidence are not model inputs.",
    }


RUNNERS = {
    "text": run_text,
    "metadata": run_metadata,
    "temporal": run_temporal,
    "behavioral": run_behavioral,
    "cross_platform": run_cross_platform,
    "multimodal": run_multimodal,
}


def main():
    parser = argparse.ArgumentParser(
        description="Run AMIPO research protector integrations."
    )
    parser.add_argument("--config", default="config/research_protectors.yaml")
    parser.add_argument("--only", choices=list(RUNNERS))
    parser.add_argument("--force", action="store_true",
                        help="Allow replacement of existing protected artifacts and run manifest.")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    OUT.mkdir(parents=True, exist_ok=True)

    enabled = cfg.get("enabled_protectors", {})
    selected = [args.only] if args.only else [
        name for name in RUNNERS if bool(enabled.get(name, False))
    ]
    if not selected:
        print("No protectors enabled in config. Existing Phase 7 outputs are preserved; nothing to run.")
        return

    # Preflight every known output before running any protector. This prevents
    # a partial run from replacing some existing artifacts before a later
    # output conflict is discovered.
    known_outputs = {
        "text": [
            OUT / "fasp_v3" / "candidate_review.csv",
            OUT / "fasp_v3" / "transformation_audit.csv",
            OUT / "fasp_v3" / "vulnerability_scores.csv",
            OUT / "fasp_v3" / "linksocial_profiles_protected.parquet",
            OUT / "fasp_v3" / "run_manifest.json",
        ],
        "metadata": [OUT / "metadata" / "metadata_v2_protected.csv"],
        "temporal": [OUT / "temporal" / "xsitetraj_gru_temporal_protected.parquet"],
        "behavioral": [OUT / "behavioral" / "xsitetraj_gru_behavioral_protected.parquet"],
        "cross_platform": [
            OUT / "cross_platform" / "linksocial_profiles_ic_protected.parquet",
            OUT / "cross_platform" / "linksocial_pair_features_ic_protected.parquet",
            OUT / "cross_platform" / "identity_compartmentalization_policy.json",
        ],
        "multimodal": [OUT / "multimodal" / "xsitetraj_multimodal_representations_protected.parquet"],
    }
    existing = sorted({
        str(path.relative_to(ROOT))
        for name in selected for path in known_outputs.get(name, [])
        if path.exists()
    })
    manifest_path = OUT / "run_manifest.json"
    if manifest_path.exists():
        existing.append(str(manifest_path.relative_to(ROOT)))
    if existing and not args.force:
        raise SystemExit(
            "Refusing to overwrite existing protector artifacts. Existing paths: "
            + ", ".join(existing)
            + ". Back them up and rerun with --force only if replacement is intended."
        )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "runs": {},
    }

    for name in selected:
        print(f"\n===== {name.upper()} =====", flush=True)
        try:
            result = RUNNERS[name](cfg)
            manifest["runs"][name] = {"status": "success", **result}
            print(
                json.dumps(manifest["runs"][name], indent=2, default=str),
                flush=True,
            )
        except Exception as exc:
            manifest["runs"][name] = {
                "status": "failed",
                "error": repr(exc),
            }
            print(f"FAILED: {exc!r}", file=sys.stderr, flush=True)

    manifest_path = OUT / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, default=str),
        encoding="utf-8",
    )

    failures = [
        key for key, value in manifest["runs"].items()
        if value["status"] != "success"
    ]
    print(f"\nManifest: {manifest_path}")
    if failures:
        print(
            "Failed protectors: " + ", ".join(failures),
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
