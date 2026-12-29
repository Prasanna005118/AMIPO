"""Phase 9 protection planner and iterative adaptive loop.

The planner evaluates configurable protection candidates against a supplied
attacker-risk evaluator.  It does not contain attacker-specific rules: the
caller supplies an evaluator that returns the measured strongest attack risk.
The documented objective is

    objective = privacy_weight * attack_score + utility_weight * utility_loss

where lower is better.  This is an experiment-management component; it does
not claim that the objective is a universal privacy metric.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

import pandas as pd


DataFrameTransformer = Callable[[pd.DataFrame], pd.DataFrame]
RiskEvaluator = Callable[[pd.DataFrame], Mapping[str, Any]]
UtilityEvaluator = Callable[[pd.DataFrame, pd.DataFrame, Iterable[str]], float]


@dataclass(frozen=True)
class PlannerCandidate:
    """A named protection transformation available to the planner."""

    name: str
    modalities: tuple[str, ...]
    transform: DataFrameTransformer
    description: str = ""


@dataclass
class CandidateEvaluation:
    """Measured result for one candidate from one planner iteration."""

    candidate: str
    attack_score: float
    utility_loss: float
    objective: float
    attack_type: str
    model: str
    confidence: float
    important_features: list[str] = field(default_factory=list)
    modalities: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "attack_score": self.attack_score,
            "utility_loss": self.utility_loss,
            "objective": self.objective,
            "attack_type": self.attack_type,
            "model": self.model,
            "confidence": self.confidence,
            "important_features": list(self.important_features),
            "modalities": list(self.modalities),
            "metrics": dict(self.metrics),
        }


@dataclass
class PlannerResult:
    """Complete trace of an adaptive planning run."""

    final_df: pd.DataFrame
    history: list[dict[str, Any]]
    stop_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "history": list(self.history),
            "stop_reason": self.stop_reason,
        }


class ProtectionPlanner:
    """Select protection candidates using measured attack risk and utility loss."""

    def __init__(
        self,
        candidates: Iterable[PlannerCandidate],
        risk_evaluator: RiskEvaluator,
        utility_evaluator: Optional[UtilityEvaluator] = None,
        *,
        privacy_weight: float = 0.75,
        utility_weight: float = 0.25,
        utility_budget: float = 1.0,
        target_attack_score: float = 0.0,
        min_objective_improvement: float = 1e-6,
        max_iterations: int = 3,
    ) -> None:
        if privacy_weight < 0 or utility_weight < 0:
            raise ValueError("privacy_weight and utility_weight must be >= 0")
        if privacy_weight + utility_weight <= 0:
            raise ValueError("At least one objective weight must be > 0")
        if utility_budget < 0:
            raise ValueError("utility_budget must be >= 0")
        if not 0 <= target_attack_score <= 1:
            raise ValueError("target_attack_score must be between 0 and 1")
        if min_objective_improvement < 0:
            raise ValueError("min_objective_improvement must be >= 0")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")

        self.candidates = list(candidates)
        if not self.candidates:
            raise ValueError("At least one protection candidate is required")
        names = [c.name for c in self.candidates]
        if len(names) != len(set(names)):
            raise ValueError("Protection candidate names must be unique")

        self.risk_evaluator = risk_evaluator
        self.utility_evaluator = utility_evaluator or self._default_utility
        self.privacy_weight = float(privacy_weight)
        self.utility_weight = float(utility_weight)
        self.utility_budget = float(utility_budget)
        self.target_attack_score = float(target_attack_score)
        self.min_objective_improvement = float(min_objective_improvement)
        self.max_iterations = int(max_iterations)

    @staticmethod
    def _default_utility(original: pd.DataFrame, protected: pd.DataFrame, modalities: Iterable[str]) -> float:
        """Simple structural-change proxy in [0, 1].

        A modality is considered changed when any selected column changes in a
        row.  This is deliberately a generic fallback; modality-specific
        utility metrics should be supplied for research experiments.
        """
        modalities = set(modalities)
        columns: list[str] = []
        if "metadata" in modalities and "metadata" in original.columns:
            columns.append("metadata")
        if "temporal" in modalities and "timestamp" in original.columns:
            columns.append("timestamp")
        if "behavior" in modalities:
            columns.extend([c for c in ("behavior", "interaction") if c in original.columns])
        if not columns or len(original) == 0:
            return 0.0
        changed = pd.Series(False, index=original.index)
        for column in columns:
            changed |= original[column].astype(str).to_numpy() != protected[column].astype(str).to_numpy()
        return float(changed.mean())

    def _objective(self, attack_score: float, utility_loss: float) -> float:
        return self.privacy_weight * attack_score + self.utility_weight * utility_loss

    @staticmethod
    def _normalise_risk(raw: Mapping[str, Any]) -> dict[str, Any]:
        if "attack_score" not in raw:
            raise KeyError("risk evaluator must return 'attack_score'")
        score = float(raw["attack_score"])
        if not 0 <= score <= 1:
            raise ValueError("attack_score must be between 0 and 1")
        return {
            "attack_score": score,
            "attack_type": str(raw.get("attack_type", "unknown")),
            "model": str(raw.get("model", "unknown")),
            "confidence": float(raw.get("confidence", 0.0)),
            "important_features": list(raw.get("important_features", [])),
            "modalities": list(raw.get("modalities", [])),
            "metrics": dict(raw.get("metrics", {})),
        }

    def evaluate_candidate(self, original: pd.DataFrame, current: pd.DataFrame, candidate: PlannerCandidate) -> CandidateEvaluation:
        protected = candidate.transform(current.copy())
        if not isinstance(protected, pd.DataFrame):
            raise TypeError(f"Candidate {candidate.name} must return a pandas DataFrame")
        if list(protected.columns) != list(current.columns):
            raise ValueError(f"Candidate {candidate.name} changed the dataframe schema")
        if len(protected) != len(current):
            raise ValueError(f"Candidate {candidate.name} changed the row count")

        risk = self._normalise_risk(self.risk_evaluator(protected))
        utility_loss = float(self.utility_evaluator(current, protected, candidate.modalities))
        if not 0 <= utility_loss <= 1:
            raise ValueError("utility evaluator must return a value between 0 and 1")
        if utility_loss > self.utility_budget:
            return CandidateEvaluation(
                candidate=candidate.name,
                attack_score=risk["attack_score"],
                utility_loss=utility_loss,
                objective=float("inf"),
                attack_type=risk["attack_type"],
                model=risk["model"],
                confidence=risk["confidence"],
                important_features=risk["important_features"],
                modalities=risk["modalities"],
                metrics=risk["metrics"],
            )

        return CandidateEvaluation(
            candidate=candidate.name,
            attack_score=risk["attack_score"],
            utility_loss=utility_loss,
            objective=self._objective(risk["attack_score"], utility_loss),
            attack_type=risk["attack_type"],
            model=risk["model"],
            confidence=risk["confidence"],
            important_features=risk["important_features"],
            modalities=risk["modalities"],
            metrics=risk["metrics"],
        )

    def run(self, df: pd.DataFrame) -> PlannerResult:
        current = df.copy()
        history: list[dict[str, Any]] = []

        baseline = self._normalise_risk(self.risk_evaluator(current))
        baseline_objective = self._objective(baseline["attack_score"], 0.0)
        history.append({
            "iteration": 0,
            "selected_candidate": None,
            "attack_score": baseline["attack_score"],
            "utility_loss": 0.0,
            "objective": baseline_objective,
            "attack_type": baseline["attack_type"],
            "model": baseline["model"],
            "confidence": baseline["confidence"],
            "important_features": baseline["important_features"],
            "modalities": baseline["modalities"],
            "metrics": baseline["metrics"],
        })

        if baseline["attack_score"] <= self.target_attack_score:
            return PlannerResult(current, history, "target_attack_score_reached")

        for iteration in range(1, self.max_iterations + 1):
            evaluations = [
                self.evaluate_candidate(df, current, candidate)
                for candidate in self.candidates
            ]
            best = min(evaluations, key=lambda item: (item.objective, item.candidate))

            if not pd.notna(best.objective) or best.objective == float("inf"):
                return PlannerResult(current, history, "no_candidate_within_utility_budget")

            previous_objective = float(history[-1]["objective"])
            improvement = previous_objective - best.objective
            if improvement < self.min_objective_improvement:
                return PlannerResult(current, history, "no_objective_improvement")

            selected = next(candidate for candidate in self.candidates if candidate.name == best.candidate)
            current = selected.transform(current.copy())
            history.append({
                "iteration": iteration,
                "selected_candidate": best.candidate,
                "attack_score": best.attack_score,
                "utility_loss": best.utility_loss,
                "objective": best.objective,
                "objective_improvement": improvement,
                "attack_type": best.attack_type,
                "model": best.model,
                "confidence": best.confidence,
                "important_features": best.important_features,
                "modalities": best.modalities,
                "metrics": best.metrics,
            })

            if best.attack_score <= self.target_attack_score:
                return PlannerResult(current, history, "target_attack_score_reached")

        return PlannerResult(current, history, "max_iterations_reached")


class AdaptiveProtectionLoop(ProtectionPlanner):
    """Named alias for the Phase 9 attack-measure-protect-adapt loop."""

    pass
