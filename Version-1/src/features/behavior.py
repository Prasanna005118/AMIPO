from __future__ import annotations

from typing import Any, Iterable
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer


class BehaviorFeatureExtractor:
    """Convert behavior and interaction records into model-ready features."""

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
                child_prefix = f"{prefix}.{key}"
                output.update(BehaviorFeatureExtractor._flatten(child, child_prefix))
            return output
        if isinstance(value, (bool, np.bool_)):
            return {prefix: int(value)}
        if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
            return {prefix: float(value)}
        return {prefix: str(value)}

    def _records(self, X: Iterable[Any]) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for row in X:
            if not isinstance(row, dict):
                raise TypeError("BehaviorFeatureExtractor expects record dictionaries.")
            behavior = self._parse(row.get("behavior", {}), "behavior")
            interaction = self._parse(row.get("interaction", {}), "interaction")
            record: dict[str, Any] = {}
            record.update(self._flatten(behavior, "behavior"))
            record.update(self._flatten(interaction, "interaction"))
            records.append(record)
        return records

    def fit_transform(self, X: Iterable[Any]) -> sparse.spmatrix:
        matrix = self.vectorizer.fit_transform(self._records(X))
        self.feature_names_ = list(self.vectorizer.get_feature_names_out())
        return matrix

    def transform(self, X: Iterable[Any]) -> sparse.spmatrix:
        if not self.feature_names_:
            raise RuntimeError("Extractor must be fitted before transform().")
        return self.vectorizer.transform(self._records(X))
