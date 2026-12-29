"""AMIPO Phase 8 non-text protection.

This module provides configurable metadata, temporal, and behavioral
transformations.  Transformations are deterministic unless controlled noise
is explicitly enabled with a seed.  The implementation is a research/test
component and does not claim to reproduce any external privacy mechanism.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass
class ProtectionMeasurement:
    modality: str
    transformation: str
    changed_fraction: float
    rows: int
    utility_loss: float
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_mapping(value: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(value, Mapping):
        return dict(value), False
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("Expected a JSON object string") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object")
        return parsed, True
    raise TypeError("Expected a mapping or JSON object string")


def _restore_mapping(value: dict[str, Any], as_json: bool) -> Any:
    if as_json:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def _bucket_numeric(value: Any, width: float) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return value
    if width <= 0:
        raise ValueError("bucket width must be > 0")
    return int(math.floor(float(value) / width) * width)


class MetadataProtector:
    """Mask, remove, generalize, or coarsen metadata fields."""

    def __init__(
        self,
        mask_fields: Sequence[str] = (),
        remove_fields: Sequence[str] = (),
        generalize_fields: Optional[Mapping[str, Any]] = None,
        mask_value: str = "masked",
    ) -> None:
        self.mask_fields = tuple(mask_fields)
        self.remove_fields = tuple(remove_fields)
        self.generalize_fields = dict(generalize_fields or {})
        self.mask_value = mask_value

    def transform(self, metadata: Any) -> Any:
        data, as_json = _parse_mapping(metadata)
        for field in self.remove_fields:
            data.pop(field, None)
        for field in self.mask_fields:
            if field in data:
                data[field] = self.mask_value
        for field, rule in self.generalize_fields.items():
            if field not in data:
                continue
            data[field] = self._generalize(data[field], rule)
        return _restore_mapping(data, as_json)

    @staticmethod
    def _generalize(value: Any, rule: Any) -> Any:
        if isinstance(rule, Mapping):
            return rule.get(str(value), rule.get("__default__", value))
        if isinstance(rule, str) and rule == "prefix":
            text = str(value)
            return text.split("_", 1)[0] if "_" in text else text
        if isinstance(rule, (int, float)):
            return _bucket_numeric(value, float(rule))
        raise ValueError(f"Unsupported metadata generalization rule: {rule!r}")


class TemporalProtector:
    """Round timestamps and generalize temporal information."""

    def __init__(self, round_to: str = "1h", weekday_mode: str = "keep") -> None:
        if round_to not in {"none", "15min", "1h", "6h", "1d"}:
            raise ValueError("round_to must be one of none, 15min, 1h, 6h, 1d")
        if weekday_mode not in {"keep", "weekday_weekend"}:
            raise ValueError("weekday_mode must be keep or weekday_weekend")
        self.round_to = round_to
        self.weekday_mode = weekday_mode

    def transform_timestamp(self, value: Any) -> Any:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return value
        ts = pd.Timestamp(value)
        if self.round_to != "none":
            ts = ts.floor(self.round_to)
        return ts.isoformat()

    def transform_frame(self, df: pd.DataFrame, timestamp_column: str = "timestamp") -> pd.DataFrame:
        if timestamp_column not in df.columns:
            raise KeyError(f"Missing timestamp column: {timestamp_column}")
        out = df.copy()
        out[timestamp_column] = out[timestamp_column].map(self.transform_timestamp)
        if self.weekday_mode == "weekday_weekend":
            ts = pd.to_datetime(out[timestamp_column], utc=True)
            out["temporal_weekpart"] = np.where(ts.dt.dayofweek < 5, "weekday", "weekend")
        return out


class BehaviorProtector:
    """Coarsen behavioral/interaction fields and optionally add bounded noise."""

    def __init__(
        self,
        numeric_buckets: Optional[Mapping[str, float]] = None,
        categorical_maps: Optional[Mapping[str, Mapping[str, str]]] = None,
        remove_fields: Sequence[str] = (),
        noise_scale: float = 0.0,
        seed: int = 42,
    ) -> None:
        if noise_scale < 0:
            raise ValueError("noise_scale must be >= 0")
        self.numeric_buckets = dict(numeric_buckets or {})
        self.categorical_maps = {k: dict(v) for k, v in (categorical_maps or {}).items()}
        self.remove_fields = tuple(remove_fields)
        self.noise_scale = float(noise_scale)
        self.rng = np.random.default_rng(seed)

    def transform(self, behavior: Any) -> Any:
        data, as_json = _parse_mapping(behavior)
        for field in self.remove_fields:
            data.pop(field, None)
        for field, width in self.numeric_buckets.items():
            if field in data:
                data[field] = _bucket_numeric(data[field], float(width))
        for field, mapping in self.categorical_maps.items():
            if field in data:
                data[field] = mapping.get(str(data[field]), mapping.get("__default__", data[field]))
        if self.noise_scale > 0:
            for field in self.numeric_buckets:
                if field in data and isinstance(data[field], (int, float, np.integer, np.floating)):
                    noise = self.rng.normal(0.0, self.noise_scale)
                    data[field] = max(0, int(round(float(data[field]) + noise)))
        return _restore_mapping(data, as_json)


class NonTextProtectionPipeline:
    """Apply configurable Phase 8 transformations to a normalized dataframe."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None, seed: int = 42) -> None:
        self.config = dict(config or {})
        self.seed = seed

    def protect_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config.get("metadata", {})
        protector = MetadataProtector(
            mask_fields=cfg.get("mask_fields", []),
            remove_fields=cfg.get("remove_fields", []),
            generalize_fields=cfg.get("generalize_fields", {}),
            mask_value=cfg.get("mask_value", "masked"),
        )
        out = df.copy()
        if "metadata" not in out.columns:
            raise KeyError("Missing metadata column")
        out["metadata"] = out["metadata"].map(protector.transform)
        return out

    def protect_temporal(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config.get("temporal", {})
        protector = TemporalProtector(
            round_to=cfg.get("round_to", "1h"),
            weekday_mode=cfg.get("weekday_mode", "keep"),
        )
        return protector.transform_frame(df, cfg.get("timestamp_column", "timestamp"))

    def protect_behavior(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config.get("behavior", {})
        protector = BehaviorProtector(
            numeric_buckets=cfg.get("numeric_buckets", {}),
            categorical_maps=cfg.get("categorical_maps", {}),
            remove_fields=cfg.get("remove_fields", []),
            noise_scale=cfg.get("noise_scale", 0.0),
            seed=cfg.get("seed", self.seed),
        )
        out = df.copy()
        for column in cfg.get("columns", ["behavior", "interaction"]):
            if column in out.columns:
                out[column] = out[column].map(protector.transform)
        return out

    def protect(self, df: pd.DataFrame, modalities: Iterable[str] = ("metadata", "temporal", "behavior")) -> pd.DataFrame:
        out = df.copy()
        for modality in modalities:
            if modality == "metadata":
                out = self.protect_metadata(out)
            elif modality == "temporal":
                out = self.protect_temporal(out)
            elif modality == "behavior":
                out = self.protect_behavior(out)
            else:
                raise ValueError(f"Unsupported modality: {modality}")
        return out


def measure_utility(
    original: pd.DataFrame,
    protected: pd.DataFrame,
    modalities: Iterable[str] = ("metadata", "temporal", "behavior"),
    temporal_round_to: str = "1h",
) -> list[ProtectionMeasurement]:
    if len(original) != len(protected):
        raise ValueError("original and protected must have the same number of rows")
    rows = len(original)
    results: list[ProtectionMeasurement] = []

    def _changed(column: str):
        ch = original[column].astype(str).to_numpy() != protected[column].astype(str).to_numpy()
        frac = float(ch.mean()) if rows else 0.0
        return ch, frac

    if "metadata" in modalities:
        ch, frac = _changed("metadata")
        results.append(ProtectionMeasurement("metadata", "configured", frac, rows, frac, {"changed_rows": int(ch.sum())}))

    if "temporal" in modalities:
        intervals = {"none": 0.0, "15min": 900.0, "1h": 3600.0, "6h": 21600.0, "1d": 86400.0}
        if temporal_round_to not in intervals:
            raise ValueError("temporal_round_to must be one of none, 15min, 1h, 6h, 1d")
        a = pd.to_datetime(original["timestamp"], utc=True)
        b = pd.to_datetime(protected["timestamp"], utc=True)
        delta = (b - a).abs().dt.total_seconds()
        mean_shift = float(delta.mean()) if rows else 0.0
        max_shift = float(delta.max()) if rows else 0.0
        frac = float((delta > 0).mean()) if rows else 0.0
        interval = intervals[temporal_round_to]
        loss = min(max(mean_shift / interval, 0.0), 1.0) if interval > 0 else 0.0
        results.append(ProtectionMeasurement("temporal", "timestamp_rounding", frac, rows, loss, {
            "mean_absolute_shift_seconds": mean_shift,
            "max_shift_seconds": max_shift,
            "round_to": temporal_round_to,
            "normalization_interval_seconds": interval,
        }))

    for column in ("behavior", "interaction"):
        if column in original.columns and column in protected.columns and (
            column in modalities or "behavior" in modalities
        ):
            ch, frac = _changed(column)
            results.append(ProtectionMeasurement(column, "configured", frac, rows, frac, {"changed_rows": int(ch.sum())}))

    return results
