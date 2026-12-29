from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


class MultimodalFeatureExtractor:
    """
    Combine text, metadata, temporal, behavior, and interaction
    into one leakage-safe multimodal representation.

    user_id and platform are never used as features.
    """

    def __init__(
        self,
        max_text_features: int = 5000,
        text_ngram_range: tuple[int, int] = (3, 5),
    ) -> None:
        self.max_text_features = max_text_features
        self.text_ngram_range = text_ngram_range

        self.text_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=text_ngram_range,
            max_features=max_text_features,
            lowercase=True,
            min_df=1,
        )
        self.numeric_scaler = StandardScaler()

        self.feature_names_: List[str] = []
        self._structured_specs: List[Tuple[str, str, str, List[str] | None]] = []
        self._fitted = False

    @staticmethod
    def _safe_dict(value: Any) -> Dict[str, Any]:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _as_string(value: Any) -> str:
        if value is None:
            return "missing"
        text = str(value).strip()
        return text if text else "missing"

    @staticmethod
    def _numeric_or_none(value: Any) -> float | None:
        try:
            if value is None:
                return None
            result = float(value)
            if np.isfinite(result):
                return result
        except (TypeError, ValueError):
            pass
        return None

    def _fit_structured_schema(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, List[str]]:
        metadata_keys = sorted({
            key for value in df["metadata"]
            for key in self._safe_dict(value)
        })
        behavior_keys = sorted({
            key for value in df["behavior"]
            for key in self._safe_dict(value)
        })
        interaction_keys = sorted({
            key for value in df["interaction"]
            for key in self._safe_dict(value)
        })

        specs: List[Tuple[str, str, str, List[str] | None]] = []
        names: List[str] = []

        for prefix, column, keys in (
            ("metadata", "metadata", metadata_keys),
            ("behavior", "behavior", behavior_keys),
            ("interaction", "interaction", interaction_keys),
        ):
            for key in keys:
                values = [
                    self._as_string(self._safe_dict(value).get(key))
                    for value in df[column]
                    if key in self._safe_dict(value)
                ]
                numeric = bool(values) and all(
                    self._numeric_or_none(v) is not None for v in values
                )

                if numeric:
                    specs.append((prefix, column, key, None))
                    names.append(f"{prefix}.{key}")
                else:
                    categories = sorted(set(values)) or ["missing"]
                    specs.append((prefix, column, key, categories))
                    names.extend(
                        f"{prefix}.{key}={category}"
                        for category in categories
                    )

        temporal_names = [
            "temporal.hour_sin",
            "temporal.hour_cos",
            "temporal.weekday_sin",
            "temporal.weekday_cos",
        ]

        specs.extend([
            ("temporal", "timestamp", "hour_sin", None),
            ("temporal", "timestamp", "hour_cos", None),
            ("temporal", "timestamp", "weekday_sin", None),
            ("temporal", "timestamp", "weekday_cos", None),
        ])
        names.extend(temporal_names)

        self._structured_specs = specs
        matrix = self._transform_structured(df)
        return matrix, names

    def _transform_structured(self, df: pd.DataFrame) -> np.ndarray:
        if not self._structured_specs:
            return np.empty((len(df), 0), dtype=np.float64)

        rows: List[List[float]] = []

        timestamps = pd.to_datetime(df["timestamp"], errors="coerce")

        for index, row in df.iterrows():
            values: List[float] = []

            for prefix, column, key, categories in self._structured_specs:
                if prefix == "temporal":
                    timestamp = timestamps.loc[index]
                    if pd.isna(timestamp):
                        hour = 0.0
                        weekday = 0.0
                    else:
                        hour = float(timestamp.hour)
                        weekday = float(timestamp.weekday())

                    if key == "hour_sin":
                        values.append(np.sin(2.0 * np.pi * hour / 24.0))
                    elif key == "hour_cos":
                        values.append(np.cos(2.0 * np.pi * hour / 24.0))
                    elif key == "weekday_sin":
                        values.append(np.sin(2.0 * np.pi * weekday / 7.0))
                    elif key == "weekday_cos":
                        values.append(np.cos(2.0 * np.pi * weekday / 7.0))
                    continue

                record = self._safe_dict(row[column])
                raw = record.get(key)

                if categories is None:
                    numeric = self._numeric_or_none(raw)
                    values.append(0.0 if numeric is None else numeric)
                else:
                    current = self._as_string(raw)
                    values.extend(
                        1.0 if current == category else 0.0
                        for category in categories
                    )

            rows.append(values)

        return np.asarray(rows, dtype=np.float64)

    def fit(self, df: pd.DataFrame) -> "MultimodalFeatureExtractor":
        self._validate_input(df)

        text = df["text"].fillna("").astype(str)
        self.text_vectorizer.fit(text)

        structured, names = self._fit_structured_schema(df)
        self.numeric_scaler.fit(structured)

        text_names = [
            f"text.char_tfidf:{name}"
            for name in self.text_vectorizer.get_feature_names_out()
        ]
        self.feature_names_ = text_names + names
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> csr_matrix:
        if not self._fitted:
            raise RuntimeError(
                "MultimodalFeatureExtractor must be fitted before transform()."
            )

        self._validate_input(df)

        text = df["text"].fillna("").astype(str)
        text_matrix = self.text_vectorizer.transform(text)

        structured = self._transform_structured(df)
        structured_scaled = self.numeric_scaler.transform(structured)
        structured_matrix = csr_matrix(structured_scaled)

        return hstack([text_matrix, structured_matrix], format="csr")

    def fit_transform(self, df: pd.DataFrame) -> csr_matrix:
        self.fit(df)
        return self.transform(df)

    def get_feature_names_out(self) -> List[str]:
        if not self._fitted:
            raise RuntimeError(
                "Feature extractor has not been fitted yet."
            )
        return list(self.feature_names_)

    @staticmethod
    def _validate_input(df: pd.DataFrame) -> None:
        required = {
            "text",
            "timestamp",
            "metadata",
            "interaction",
            "behavior",
        }
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )
