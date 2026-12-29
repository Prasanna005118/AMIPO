"""Identity Leakage Index (ILI) aggregation utilities.

ILI is an aggregation of measured attacker-success scores. It does not invent
weights for individual attackers; the caller chooses one of three transparent
aggregation strategies: mean, worst-case, or explicitly configured weighted
risk. Scores are expected to be normalized to [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ILIResult:
    """Computed ILI and the normalized attacker scores used to compute it."""

    value: float
    strategy: str
    scores: dict[str, float]
    weights: dict[str, float] | None = None


class IdentityLeakageIndex:
    """Compute configurable ILI values from measured attacker risk scores."""

    STRATEGIES = {"mean", "worst_case", "weighted"}

    @staticmethod
    def _validate_scores(scores: Mapping[str, float]) -> dict[str, float]:
        if not scores:
            raise ValueError("At least one attacker score is required.")
        clean: dict[str, float] = {}
        for name, score in scores.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Attacker names must be non-empty strings.")
            value = float(score)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Attacker score for {name!r} must be in [0, 1].")
            clean[name] = value
        return clean

    @classmethod
    def compute(
        cls,
        scores: Mapping[str, float] | Sequence[float],
        strategy: str = "mean",
        weights: Mapping[str, float] | None = None,
    ) -> ILIResult:
        """Compute mean, worst-case, or explicitly weighted ILI.

        A sequence is accepted for convenience and receives deterministic names
        ``attacker_0``, ``attacker_1``, ... . Weighted ILI requires a mapping.
        """
        strategy = str(strategy).lower().strip()
        if strategy not in cls.STRATEGIES:
            raise ValueError(f"Unknown ILI strategy: {strategy!r}")

        if isinstance(scores, Mapping):
            normalized = cls._validate_scores(scores)
        else:
            normalized = cls._validate_scores({f"attacker_{i}": v for i, v in enumerate(scores)})

        values = list(normalized.values())
        if strategy == "mean":
            value = sum(values) / len(values)
            return ILIResult(value=value, strategy=strategy, scores=normalized)

        if strategy == "worst_case":
            value = max(values)
            return ILIResult(value=value, strategy=strategy, scores=normalized)

        if weights is None:
            raise ValueError("Weighted ILI requires explicit attacker weights.")
        if set(weights) != set(normalized):
            raise ValueError("Weighted ILI weights must match attacker names exactly.")
        clean_weights = {name: float(weight) for name, weight in weights.items()}
        if any(weight < 0.0 for weight in clean_weights.values()):
            raise ValueError("ILI weights cannot be negative.")
        total = sum(clean_weights.values())
        if total <= 0.0:
            raise ValueError("ILI weights must have a positive total.")
        clean_weights = {name: weight / total for name, weight in clean_weights.items()}
        value = sum(normalized[name] * clean_weights[name] for name in normalized)
        return ILIResult(
            value=value,
            strategy=strategy,
            scores=normalized,
            weights=clean_weights,
        )
