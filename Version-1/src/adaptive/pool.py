from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional


@dataclass
class AttackResult:
    """Normalized result from one attacker in the pool."""

    attack_type: str
    model: str
    attack_score: float
    confidence: float
    metrics: Dict[str, float]
    important_features: List[Dict[str, Any]]
    modalities: List[str]
    attacker: Any

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "attack_type": self.attack_type,
            "model": self.model,
            "attack_score": self.attack_score,
            "confidence": self.confidence,
            "metrics": self.metrics,
            "important_features": self.important_features,
            "modalities": self.modalities,
        }
        return data


@dataclass
class AttackerSpec:
    """Registration record for an attacker and its data adapter.

    fit_fn and evaluate_fn receive the attacker plus the train/test dataframes.
    This keeps the pool independent of representation-specific attacker APIs and
    makes previously unseen attackers pluggable without changing AttackPool.
    """

    name: str
    attack_type: str
    modalities: List[str]
    factory: Callable[[], Any]
    fit_fn: Callable[[Any, Any, Any], None]
    evaluate_fn: Callable[[Any, Any], Dict[str, float]]


class AttackPool:
    """Registry and evaluator for heterogeneous identity attackers."""

    def __init__(self, score_metric: str = "macro_f1") -> None:
        self.score_metric = score_metric
        self._specs: List[AttackerSpec] = []
        self.results: List[AttackResult] = []

    def register(self, spec: AttackerSpec) -> None:
        if any(existing.name == spec.name for existing in self._specs):
            raise ValueError(f"Attacker already registered: {spec.name}")
        self._specs.append(spec)

    def names(self) -> List[str]:
        return [spec.name for spec in self._specs]

    def evaluate(self, train_df: Any, test_df: Any) -> List[AttackResult]:
        if not self._specs:
            raise ValueError("AttackPool is empty. Register at least one attacker.")

        results: List[AttackResult] = []
        for spec in self._specs:
            attacker = spec.factory()
            spec.fit_fn(attacker, train_df, test_df)
            metrics = spec.evaluate_fn(attacker, test_df)
            score = float(metrics.get(self.score_metric, metrics.get("accuracy", 0.0)))
            confidence = _confidence_from_metrics(metrics)
            importance = _safe_importance(attacker)
            results.append(
                AttackResult(
                    attack_type=spec.attack_type,
                    model=spec.name,
                    attack_score=score,
                    confidence=confidence,
                    metrics=metrics,
                    important_features=importance,
                    modalities=list(spec.modalities),
                    attacker=attacker,
                )
            )

        self.results = sorted(results, key=lambda item: item.attack_score, reverse=True)
        return self.results

    def strongest(self) -> AttackResult:
        if not self.results:
            raise ValueError("No attack results available. Call evaluate() first.")
        return self.results[0]

    def summary(self) -> List[Dict[str, Any]]:
        return [result.to_dict() for result in self.results]


def _safe_importance(attacker: Any) -> List[Dict[str, Any]]:
    try:
        value = attacker.get_feature_importance()
        if value is None:
            return []
        return list(value)
    except (AttributeError, TypeError, ValueError):
        return []


def _confidence_from_metrics(metrics: Dict[str, float]) -> float:
    """Use the measured attack score as a transparent confidence proxy.

    This is NOT calibrated probability. It is a normalized risk score exposed
    to the protection planner until a separately calibrated confidence model is
    introduced.
    """
    score = metrics.get("macro_f1", metrics.get("accuracy", 0.0))
    return max(0.0, min(1.0, float(score)))
