from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import numpy as np

@dataclass(frozen=True)
class FamilyScore:
    family: str
    score: float
    baseline: float
    normalized_leakage: float
    metric: str
    dataset: str
    coverage: float | None = None

def normalized_leakage(score: float, baseline: float) -> float:
    if not (0 <= baseline < 1):
        raise ValueError(f"Baseline must be in [0,1): {baseline}")
    if not np.isfinite(score) or not np.isfinite(baseline):
        raise ValueError("Score and baseline must be finite")
    return float(np.clip((score - baseline) / (1.0 - baseline), 0.0, 1.0))

def aggregate_family_scores(scores: Iterable[FamilyScore], family_weights=None,
                             dataset_aggregation="min"):
    """Aggregate valid dataset strata within each family.

    `min` is a conservative sensitivity choice, not a universal statistical
    estimator. `mean` and `max` are provided for explicit sensitivity analysis.
    """
    by_family = {}
    for item in scores:
        by_family.setdefault(item.family, []).append(item.normalized_leakage)
    if not by_family:
        raise ValueError("No valid attacker family scores supplied")
    reducers = {"min": np.min, "mean": np.mean, "max": np.max}
    if dataset_aggregation not in reducers:
        raise ValueError(f"Unknown dataset aggregation: {dataset_aggregation}")
    family = {k: float(reducers[dataset_aggregation](v)) for k, v in by_family.items()}
    return family

def calculate_ili(family_scores: dict[str, float], alpha=0.5,
                  specialized_families=None, family_weights=None):
    """ILI = 100 * [alpha * max(all families) + (1-alpha)*weighted specialized mean]."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    if not family_scores:
        raise ValueError("family_scores is empty")
    values = np.asarray(list(family_scores.values()), dtype=float)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("All normalized family scores must be finite and in [0,1]")
    if specialized_families is None:
        specialized_families = [k for k in family_scores if k != "multimodal"]
    selected = {k: family_scores[k] for k in specialized_families if k in family_scores}
    if not selected:
        raise ValueError("No specialized family scores available")
    weights = family_weights or {k: 1.0 for k in selected}
    raw = {k: float(weights.get(k, 0.0)) for k in selected}
    if any(v < 0 for v in raw.values()) or sum(raw.values()) <= 0:
        raise ValueError("Specialized family weights must be nonnegative with positive sum")
    total = sum(raw.values())
    normalized_weights = {k: v / total for k, v in raw.items()}
    weighted_mean = sum(selected[k] * normalized_weights[k] for k in selected)
    maximum = max(family_scores.values())
    return {
        "ili": float(100 * (alpha * maximum + (1-alpha) * weighted_mean)),
        "alpha": float(alpha),
        "maximum_component": float(maximum),
        "maximum_families": [k for k,v in family_scores.items() if np.isclose(v, maximum)],
        "specialized_weighted_mean": float(weighted_mean),
        "specialized_families": list(selected),
        "specialized_weights": normalized_weights,
        "family_scores": {k: float(v) for k,v in family_scores.items()},
    }

def alpha_sweep(family_scores, alphas=None, **kwargs):
    alphas = np.linspace(0, 1, 11) if alphas is None else alphas
    return [calculate_ili(family_scores, float(a), **kwargs) for a in alphas]
