from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

from .base import BaseAttacker
from src.features.temporal import TemporalBehaviorFeatureExtractor


class TemporalBehaviorAttacker(BaseAttacker):
    """Infer account identity from temporal activity and structured behavior."""

    name = "temporal_behavior_attacker"

    def __init__(self, C: float = 2.0, max_iter: int = 2000) -> None:
        self.extractor = TemporalBehaviorFeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.model = make_pipeline(
            LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", random_state=42)
        )
        self.classes_: np.ndarray | None = None

    @staticmethod
    def _values(X: Any) -> list[Any]:
        if hasattr(X, "to_dict") and hasattr(X, "columns"):
            columns = set(X.columns)
            required = {"timestamp"}
            if not required.issubset(columns):
                raise ValueError("Temporal attacker requires a 'timestamp' column.")
            return X.to_dict(orient="records")
        if hasattr(X, "tolist") and not isinstance(X, list):
            return X.tolist()
        return list(X)

    def fit(self, X: Any, y: Any) -> "TemporalBehaviorAttacker":
        values = self._values(X)
        matrix = self.extractor.fit_transform(values)
        encoded = self.label_encoder.fit_transform(np.asarray(y).astype(str))
        self.model.fit(matrix, encoded)
        self.classes_ = self.label_encoder.classes_
        return self

    def _transform(self, X: Any):
        return self.extractor.transform(self._values(X))

    def predict(self, X: Any) -> np.ndarray:
        encoded = self.model.predict(self._transform(X))
        return self.label_encoder.inverse_transform(encoded)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model.predict_proba(self._transform(X))

    def get_feature_importance(self) -> list[dict[str, Any]]:
        classifier = self.model[-1]
        coefficients = classifier.coef_
        importance = np.mean(np.abs(coefficients), axis=0)
        order = np.argsort(importance)[::-1]
        return [
            {"feature": self.extractor.feature_names_[int(i)], "importance": float(importance[i])}
            for i in order
        ]
