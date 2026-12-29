"""Configurable Phase 8 protection candidate registry."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, Mapping

import pandas as pd

from .nontext import NonTextProtectionPipeline, measure_utility


@dataclass(frozen=True)
class ProtectionCandidate:
    name: str
    modalities: tuple[str, ...]
    config: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProtectionCandidateRegistry:
    """Register and apply independently configurable protection candidates."""

    def __init__(self, candidates: Iterable[ProtectionCandidate] = ()) -> None:
        self._candidates: dict[str, ProtectionCandidate] = {}
        for candidate in candidates:
            self.register(candidate)

    def register(self, candidate: ProtectionCandidate) -> None:
        if candidate.name in self._candidates:
            raise ValueError(f"Protection candidate already registered: {candidate.name}")
        self._candidates[candidate.name] = candidate

    def names(self) -> list[str]:
        return list(self._candidates)

    def get(self, name: str) -> ProtectionCandidate:
        if name not in self._candidates:
            raise KeyError(f"Unknown protection candidate: {name}")
        return self._candidates[name]

    def apply(self, name: str, df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        candidate = self.get(name)
        pipeline = NonTextProtectionPipeline(candidate.config, seed=seed)
        protected = pipeline.protect(df, candidate.modalities)
        measurements = [m.to_dict() for m in measure_utility(df, protected, candidate.modalities)]
        return protected, measurements

    def summary(self) -> list[dict[str, Any]]:
        return [candidate.to_dict() for candidate in self._candidates.values()]
