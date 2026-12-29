from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

from .base import BaseAttacker
from src.features.linkability import CrossPlatformLinkabilityFeatureExtractor


class CrossPlatformLinkabilityAttacker(BaseAttacker):
    """Link anonymized records across platforms using platform-independent signals.

    Training is performed on one platform and evaluation is performed on a
    different platform. The platform column is never passed to the model.
    """

    name = "cross_platform_linkability_attacker"

    def __init__(self, source_platform: str, C: float = 2.0, max_iter: int = 2000) -> None:
        if not source_platform:
            raise ValueError("source_platform must be non-empty.")
        self.source_platform = source_platform
        self.extractor = CrossPlatformLinkabilityFeatureExtractor()
        self.label_encoder = LabelEncoder()
        self.model = make_pipeline(
            LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", random_state=42)
        )
        self.classes_: np.ndarray | None = None

    @staticmethod
    def _frame(X: Any) -> pd.DataFrame:
        if not hasattr(X, "columns"):
            raise TypeError("CrossPlatformLinkabilityAttacker expects a pandas DataFrame.")
        frame = X.copy()
        required = {"platform", "metadata", "behavior", "interaction"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Cross-platform attacker requires columns: {sorted(missing)}")
        return frame

    def fit(self, X: Any, y: Any) -> "CrossPlatformLinkabilityAttacker":
        frame = self._frame(X)
        mask = frame["platform"].astype(str).eq(self.source_platform)
        if not mask.any():
            raise ValueError(f"No rows found for source platform '{self.source_platform}'.")
        source = frame.loc[mask].reset_index(drop=True)
        labels = np.asarray(y)[mask.to_numpy()]
        encoded = self.label_encoder.fit_transform(labels.astype(str))
        matrix = self.extractor.fit_transform(source)
        self.model.fit(matrix, encoded)
        self.classes_ = self.label_encoder.classes_
        return self

    def _transform(self, X: Any):
        return self.extractor.transform(self._frame(X))

    def predict(self, X: Any) -> np.ndarray:
        encoded = self.model.predict(self._transform(X))
        return self.label_encoder.inverse_transform(encoded)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model.predict_proba(self._transform(X))

    def evaluate_cross_platform(self, X: Any, y: Any, target_platform: str, top_k: int = 3) -> dict[str, Any]:
        frame = self._frame(X)
        mask = frame["platform"].astype(str).eq(target_platform)
        if not mask.any():
            raise ValueError(f"No rows found for target platform '{target_platform}'.")
        target = frame.loc[mask].reset_index(drop=True)
        labels = np.asarray(y)[mask.to_numpy()]
        return self.evaluate(target, labels, top_k=top_k)

    def get_feature_importance(self) -> list[dict[str, Any]]:
        classifier = self.model[-1]
        coefficients = classifier.coef_
        importance = np.mean(np.abs(coefficients), axis=0)
        order = np.argsort(importance)[::-1]
        return [
            {"feature": self.extractor.feature_names_[int(i)], "importance": float(importance[i])}
            for i in order
        ]
