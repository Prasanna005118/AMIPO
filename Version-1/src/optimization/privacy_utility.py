"""Transparent privacy-utility objective and candidate comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, Any


@dataclass(frozen=True)
class UtilityMeasure:
    """Utility value and derived loss, both normalized to [0, 1]."""

    value: float
    loss: float
    name: str


@dataclass(frozen=True)
class CandidateEvaluation:
    """Evaluation record for one protection candidate."""

    name: str
    privacy_loss: float
    utility_loss: float
    objective: float
    ili: float
    details: dict[str, Any]


class PrivacyUtilityObjective:
    """Evaluate protection candidates using a weighted privacy/utility loss.

    Lower objective is better. ``privacy_loss`` is the measured ILI. Utility
    is represented as a normalized retained-utility value, so
    ``utility_loss = 1 - utility``.
    """

    def __init__(self, privacy_weight: float = 0.75, utility_weight: float = 0.25):
        self.privacy_weight = float(privacy_weight)
        self.utility_weight = float(utility_weight)
        if self.privacy_weight < 0 or self.utility_weight < 0:
            raise ValueError("Objective weights cannot be negative.")
        if self.privacy_weight + self.utility_weight <= 0:
            raise ValueError("At least one objective weight must be positive.")
        total = self.privacy_weight + self.utility_weight
        self.privacy_weight /= total
        self.utility_weight /= total

    @staticmethod
    def utility_to_loss(utility: float) -> float:
        utility = float(utility)
        if not 0.0 <= utility <= 1.0:
            raise ValueError("Utility must be in [0, 1].")
        return 1.0 - utility

    def objective(self, privacy_loss: float, utility_loss: float) -> float:
        privacy_loss = float(privacy_loss)
        utility_loss = float(utility_loss)
        if not 0.0 <= privacy_loss <= 1.0:
            raise ValueError("Privacy loss must be in [0, 1].")
        if not 0.0 <= utility_loss <= 1.0:
            raise ValueError("Utility loss must be in [0, 1].")
        return self.privacy_weight * privacy_loss + self.utility_weight * utility_loss

    def evaluate(
        self,
        name: str,
        ili: float,
        utility: float,
        details: Mapping[str, Any] | None = None,
    ) -> CandidateEvaluation:
        privacy_loss = float(ili)
        utility_loss = self.utility_to_loss(utility)
        return CandidateEvaluation(
            name=str(name),
            privacy_loss=privacy_loss,
            utility_loss=utility_loss,
            objective=self.objective(privacy_loss, utility_loss),
            ili=privacy_loss,
            details=dict(details or {}),
        )

    @staticmethod
    def select_best(candidates: Sequence[CandidateEvaluation]) -> CandidateEvaluation:
        if not candidates:
            raise ValueError("At least one candidate evaluation is required.")
        return min(candidates, key=lambda candidate: candidate.objective)

    @staticmethod
    def improvement(baseline: CandidateEvaluation, candidate: CandidateEvaluation) -> float:
        """Positive means the candidate has a lower objective than baseline."""
        return baseline.objective - candidate.objective


class ModalityUtility:
    """Small, explicit utility helpers used by the Phase 10 experiment.

    These are experiment metrics, not claims of universal utility. Each helper
    returns a normalized retained-utility value.
    """

    @staticmethod
    def categorical_preservation(original: Sequence[Any], protected: Sequence[Any]) -> float:
        if len(original) != len(protected):
            raise ValueError("Original and protected sequences must have equal length.")
        if not original:
            return 1.0
        return sum(a == b for a, b in zip(original, protected)) / len(original)

    @staticmethod
    def numeric_similarity(original: Sequence[float], protected: Sequence[float]) -> float:
        if len(original) != len(protected):
            raise ValueError("Original and protected sequences must have equal length.")
        if not original:
            return 1.0
        scale = max(max(abs(float(x)) for x in original), 1.0)
        mean_abs_error = sum(abs(float(a) - float(b)) for a, b in zip(original, protected)) / len(original)
        return max(0.0, 1.0 - mean_abs_error / scale)

    @staticmethod
    def normalized_timestamp_precision(original_seconds: Sequence[float], protected_seconds: Sequence[float]) -> float:
        """Retained temporal precision from relative timestamp displacement.

        The metric is deliberately simple and transparent for controlled test
        data: utility is one minus normalized absolute displacement.
        """
        return ModalityUtility.numeric_similarity(original_seconds, protected_seconds)
