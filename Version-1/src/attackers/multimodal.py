from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from src.attackers.base import BaseAttacker
from src.features.multimodal import MultimodalFeatureExtractor


class MultimodalAttacker(BaseAttacker):
    """
    Identity attacker operating on a combined multimodal representation.

    Modalities:
        text, metadata, temporal, behavior, interaction.

    user_id is the target label and is never a feature.
    platform is excluded from the representation.
    """

    def __init__(
        self,
        max_text_features: int = 5000,
        C: float = 2.0,
        max_iter: int = 2000,
    ) -> None:
        super().__init__()
        self.name = "multimodal_attacker"
        self.feature_extractor = MultimodalFeatureExtractor(
            max_text_features=max_text_features
        )
        self.label_encoder = LabelEncoder()
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
        )
        self.classes_: np.ndarray | None = None

    def fit(
        self,
        df: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ) -> "MultimodalAttacker":
        if y is None:
            if "user_id" not in df.columns:
                raise ValueError(
                    "user_id must be supplied either as df['user_id'] or y."
                )
            y = df["user_id"]

        X = self.feature_extractor.fit_transform(df)
        encoded_y = self.label_encoder.fit_transform(np.asarray(y))

        self.model.fit(X, encoded_y)

        # BaseAttacker.evaluate() expects this sklearn-style attribute.
        self.classes_ = self.label_encoder.classes_.copy()
        self._is_fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(
                "MultimodalAttacker must be fitted before predict()."
            )

        X = self.feature_extractor.transform(df)
        encoded_prediction = self.model.predict(X)
        return self.label_encoder.inverse_transform(encoded_prediction)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(
                "MultimodalAttacker must be fitted before predict_proba()."
            )

        X = self.feature_extractor.transform(df)
        return self.model.predict_proba(X)

    def get_feature_importance(self) -> list[Dict[str, Any]]:
        if not self._is_fitted:
            raise RuntimeError(
                "MultimodalAttacker must be fitted before "
                "get_feature_importance()."
            )

        feature_names = self.feature_extractor.get_feature_names_out()
        coefficients = np.asarray(self.model.coef_)

        if coefficients.ndim == 1:
            importance = np.abs(coefficients)
        else:
            importance = np.mean(np.abs(coefficients), axis=0)

        order = np.argsort(importance)[::-1]

        return [
            {
                "feature": feature_names[index],
                "importance": float(importance[index]),
            }
            for index in order
        ]
