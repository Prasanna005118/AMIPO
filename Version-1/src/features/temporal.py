from __future__ import annotations

from typing import Any, Iterable
import json
import math
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer


class TemporalBehaviorFeatureExtractor:
    """Extract time-of-use and structured behavior features from AMIPO records."""

    def __init__(self) -> None:
        self.vectorizer = DictVectorizer(sparse=True)
        self.feature_names_: list[str] = []

    @staticmethod
    def _categorical(value: Any) -> str:
        if value is None:
            return "missing"
        return str(value)

    def _records(self, X: Iterable[Any]) -> list[dict[str, float | str]]:
        records: list[dict[str, float | str]] = []
        for row in X:
            if not isinstance(row, dict):
                raise TypeError("TemporalBehaviorFeatureExtractor expects record dictionaries.")
            if "timestamp" not in row:
                raise ValueError("Each temporal record must contain 'timestamp'.")

            timestamp = pd.to_datetime(row["timestamp"], errors="coerce", utc=True)
            if pd.isna(timestamp):
                raise ValueError("Temporal records contain an invalid timestamp.")

            hour = float(timestamp.hour)
            minute = float(timestamp.minute)
            weekday = float(timestamp.weekday())
            day = float(timestamp.day)
            month = float(timestamp.month)

            # Cyclic encoding preserves the fact that 23:59 and 00:01 are close.
            record: dict[str, float | str] = {
                "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
                "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
                "minute_sin": math.sin(2.0 * math.pi * minute / 60.0),
                "minute_cos": math.cos(2.0 * math.pi * minute / 60.0),
                "weekday_sin": math.sin(2.0 * math.pi * weekday / 7.0),
                "weekday_cos": math.cos(2.0 * math.pi * weekday / 7.0),
                "day_of_month": day / 31.0,
                "month": month / 12.0,
                "hour_bucket": self._categorical(int(hour)),
                "weekday_bucket": self._categorical(int(weekday)),
            }

            behavior = row.get("behavior", {})
            if isinstance(behavior, str):
                try:
                    behavior = json.loads(behavior)
                except json.JSONDecodeError:
                    behavior = {"value": behavior}
            if behavior is None:
                behavior = {}
            if not isinstance(behavior, dict):
                raise TypeError("'behavior' must be a dictionary or JSON string.")

            for key, value in behavior.items():
                name = f"behavior.{key}"
                if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
                    record[name] = float(value)
                else:
                    record[name] = self._categorical(value)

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
