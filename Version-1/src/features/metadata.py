from __future__ import annotations

from typing import Any, Iterable
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer


class MetadataFeatureExtractor:
    """Convert structured metadata dictionaries into sparse one-hot features."""

    def __init__(self) -> None:
        self.vectorizer = DictVectorizer(sparse=True)
        self.feature_names_: list[str] = []

    @staticmethod
    def _flatten(value: Any, prefix: str = "") -> dict[str, str | float | int]:
        if value is None:
            return {}
        if isinstance(value, dict):
            output: dict[str, str | float | int] = {}
            for key, child in value.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                output.update(MetadataFeatureExtractor._flatten(child, child_prefix))
            return output
        if isinstance(value, (list, tuple, set)):
            return {prefix: "|".join(map(str, value))}
        if isinstance(value, (bool, np.bool_)):
            return {prefix: int(value)}
        if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
            return {prefix: float(value)}
        return {prefix: str(value)}

    def _records(self, X: Iterable[Any]) -> list[dict[str, Any]]:
        records = []
        for value in X:
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                    value = parsed
                except json.JSONDecodeError:
                    value = {"value": value}
            if isinstance(value, dict):
                records.append(self._flatten(value))
            else:
                raise TypeError("MetadataFeatureExtractor expects dictionaries or JSON strings.")
        return records

    def fit_transform(self, X: Iterable[Any]) -> sparse.spmatrix:
        matrix = self.vectorizer.fit_transform(self._records(X))
        self.feature_names_ = list(self.vectorizer.get_feature_names_out())
        return matrix

    def transform(self, X: Iterable[Any]) -> sparse.spmatrix:
        if not self.feature_names_:
            raise RuntimeError("Extractor must be fitted before transform().")
        return self.vectorizer.transform(self._records(X))
