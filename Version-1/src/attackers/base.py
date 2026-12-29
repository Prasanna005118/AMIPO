from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, top_k_accuracy_score


class BaseAttacker(ABC):
    """Common interface for identity-leakage attackers."""

    name = "base"

    @abstractmethod
    def fit(self, X: Any, y: Any) -> "BaseAttacker":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: Any) -> np.ndarray:
        raise NotImplementedError

    def predict_proba(self, X: Any) -> np.ndarray:
        raise NotImplementedError(f"{self.__class__.__name__} does not provide probabilities.")

    def evaluate(self, X: Any, y: Any, top_k: int = 3) -> dict[str, Any]:
        y_true = np.asarray(y)
        y_pred = self.predict(X)
        result: dict[str, Any] = {
            "attacker": self.name,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        }

        try:
            probabilities = self.predict_proba(X)
            classes = np.asarray(self.classes_)
            if len(classes) > 2:
                result["roc_auc"] = float(roc_auc_score(y_true, probabilities, multi_class="ovr", labels=classes))
            else:
                positive_index = 1
                result["roc_auc"] = float(roc_auc_score(y_true, probabilities[:, positive_index]))

            k = min(int(top_k), probabilities.shape[1])
            result[f"top_{k}_accuracy"] = float(top_k_accuracy_score(y_true, probabilities, k=k, labels=classes))
        except (NotImplementedError, ValueError):
            result["roc_auc"] = None
            result[f"top_{min(int(top_k), len(getattr(self, 'classes_', [])))}_accuracy"] = None

        return result

    def get_feature_importance(self):
        """Return feature importance when the underlying model exposes it."""
        raise NotImplementedError(f"{self.__class__.__name__} does not expose feature importance.")
