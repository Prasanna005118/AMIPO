from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from .base import BaseAttacker
from src.features.stylometry import StylometricFeatureExtractor


class StylometricAttacker(BaseAttacker):
    """Baseline authorship-attribution attacker using text/stylometric features."""

    name = "stylometric_attacker"

    def __init__(self, mode: str = "hybrid", max_features: int = 5000, C: float = 2.0, max_iter: int = 2000):
        self.mode = mode
        self.extractor = StylometricFeatureExtractor(mode=mode, max_features=max_features)
        self.label_encoder = LabelEncoder()
        self.model = make_pipeline(
            LogisticRegression(C=C, max_iter=max_iter, solver="liblinear" if False else "lbfgs", random_state=42)
        )
        self.classes_: np.ndarray | None = None

    def fit(self, X: Any, y: Any) -> "StylometricAttacker":
        texts = list(X)
        matrix = self.extractor.fit_transform(texts)
        encoded = self.label_encoder.fit_transform(np.asarray(y).astype(str))
        self.model.fit(matrix, encoded)
        self.classes_ = self.label_encoder.classes_
        return self

    def _transform(self, X: Any):
        return self.extractor.transform(list(X))

    def predict(self, X: Any) -> np.ndarray:
        encoded = self.model.predict(self._transform(X))
        return self.label_encoder.inverse_transform(encoded)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model.predict_proba(self._transform(X))

    def get_feature_importance(self):
        classifier = self.model[-1]
        coefficients = classifier.coef_
        importance = np.mean(np.abs(coefficients), axis=0)
        order = np.argsort(importance)[::-1]
        return [
            {"feature": self.extractor.feature_names_[int(i)], "importance": float(importance[i])}
            for i in order
        ]
