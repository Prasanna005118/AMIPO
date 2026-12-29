from __future__ import annotations

from typing import Any, Dict, List, Optional

from .pool import AttackPool, AttackResult


class AdaptiveAttacker:
    """Adaptive/unknown-attacker interface backed by a heterogeneous pool.

    The class does not assume a fixed protection rule. It evaluates the
    registered attackers, identifies the highest measured risk, and exposes
    a normalized risk record for downstream protection planning.

    If multiple attackers have the same highest score, the report explicitly
    represents the result as a tie rather than selecting one attacker based
    only on registration order.
    """

    def __init__(self, pool: AttackPool) -> None:
        self.pool = pool
        self.name = "adaptive_attacker"
        self.best_result: Optional[AttackResult] = None
        self.top_results: List[AttackResult] = []

    def evaluate_pool(self, train_df: Any, test_df: Any) -> List[AttackResult]:
        results = self.pool.evaluate(train_df, test_df)

        self.best_result = results[0] if results else None

        if results:
            top_score = results[0].attack_score
            self.top_results = [
                result
                for result in results
                if result.attack_score == top_score
            ]
        else:
            self.top_results = []

        return results

    def risk_report(self) -> Dict[str, Any]:
        if not self.top_results:
            raise ValueError("Run evaluate_pool() before requesting a risk report.")

        top_score = self.top_results[0].attack_score

        # A unique highest-scoring attacker retains the original report schema.
        if len(self.top_results) == 1:
            result = self.top_results[0]
            return {
                "attack_type": result.attack_type,
                "attack_score": top_score,
                "important_features": result.important_features,
                "modalities": result.modalities,
                "confidence": result.confidence,
                "model": result.model,
                "selection_status": "unique",
                "top_attack_count": 1,
                "top_attacks": [
                    {
                        "attack_type": result.attack_type,
                        "attack_score": result.attack_score,
                        "important_features": result.important_features,
                        "modalities": result.modalities,
                        "confidence": result.confidence,
                        "model": result.model,
                    }
                ],
            }

        # Ties must not be presented as a single winning attacker.
        top_attacks = [
            {
                "attack_type": result.attack_type,
                "attack_score": result.attack_score,
                "important_features": result.important_features,
                "modalities": result.modalities,
                "confidence": result.confidence,
                "model": result.model,
            }
            for result in self.top_results
        ]

        return {
            "attack_type": None,
            "attack_score": top_score,
            "important_features": [],
            "modalities": sorted({
                modality
                for result in self.top_results
                for modality in result.modalities
            }),
            "confidence": None,
            "model": None,
            "selection_status": "tied",
            "top_attack_count": len(self.top_results),
            "top_attacks": top_attacks,
        }

    def leaderboard(self) -> List[Dict[str, Any]]:
        return self.pool.summary()
