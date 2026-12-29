from __future__ import annotations

from typing import Any, Iterable
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer


class CrossPlatformLinkabilityFeatureExtractor:
    """Build platform-independent identity-linkability features.

    The platform field itself is deliberately excluded. The representation is
    composed from stable/behavioral signals that can persist across platforms.
    """

    def __init__(self) -> None:
        self.vectorizer = DictVectorizer(sparse=True)
        self.feature_names_: list[str] = []

    @staticmethod
    def _parse(value: Any, field: str) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{field} must be a dictionary or JSON string.") from exc
        if not isinstance(value, dict):
            raise TypeError(f"{field} must be a dictionary or JSON string.")
        return value

    @staticmethod
    def _flatten(value: Any, prefix: str) -> dict[str, str | float | int]:
        output: dict[str, str | float | int] = {}
        if isinstance(value, dict):
            for key, child in value.items():
                output.update(CrossPlatformLinkabilityFeatureExtractor._flatten(child, f"{prefix}.{key}"))
            return output
        if isinstance(value, (bool, np.bool_)):
            return {prefix: int(value)}
        if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
            return {prefix: float(value)}
        return {prefix: str(value)}

    def _records(self, X: Any) -> list[dict[str, Any]]:
        if hasattr(X, "to_dict") and hasattr(X, "columns"):
            frame = X
            required = {"metadata", "behavior", "interaction"}
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"Cross-platform attacker requires columns: {sorted(missing)}")
            rows = frame.to_dict(orient="records")
        else:
            rows = list(X)

        records: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("Cross-platform features expect record dictionaries.")
            record: dict[str, Any] = {}
            for field in ("metadata", "behavior", "interaction"):
                parsed = self._parse(row.get(field, {}), field)
                record.update(self._flatten(parsed, field))
            records.append(record)
        return records

    def fit_transform(self, X: Any) -> sparse.spmatrix:
        matrix = self.vectorizer.fit_transform(self._records(X))
        self.feature_names_ = list(self.vectorizer.get_feature_names_out())
        return matrix

    def transform(self, X: Any) -> sparse.spmatrix:
        if not self.feature_names_:
            raise RuntimeError("Extractor must be fitted before transform().")
        return self.vectorizer.transform(self._records(X))
