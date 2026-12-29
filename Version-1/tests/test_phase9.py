import unittest

import pandas as pd

from src.planning import PlannerCandidate, ProtectionPlanner


class TestPhase9(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "user_id": ["u1", "u2", "u1", "u2"],
            "metadata": ["a", "b", "a", "b"],
            "timestamp": ["t1", "t2", "t1", "t2"],
            "behavior": ["x", "y", "x", "y"],
            "interaction": ["i", "j", "i", "j"],
        })

    def test_candidate_must_be_present(self):
        with self.assertRaises(ValueError):
            ProtectionPlanner([], lambda df: {"attack_score": 0.5})

    def test_duplicate_candidate_rejected(self):
        candidate = PlannerCandidate("x", ("metadata",), lambda df: df)
        with self.assertRaises(ValueError):
            ProtectionPlanner([candidate, candidate], lambda df: {"attack_score": 0.5})

    def test_invalid_attack_score_rejected(self):
        candidate = PlannerCandidate("x", ("metadata",), lambda df: df)
        planner = ProtectionPlanner([candidate], lambda df: {"attack_score": 1.5})
        with self.assertRaises(ValueError):
            planner.run(self.df)

    def test_candidate_schema_and_row_count_preserved(self):
        def bad(df):
            return df.drop(columns=["metadata"])

        candidate = PlannerCandidate("bad", ("metadata",), bad)
        planner = ProtectionPlanner([candidate], lambda df: {"attack_score": 0.5})
        with self.assertRaises(ValueError):
            planner.run(self.df)

    def test_candidate_selection_reduces_risk(self):
        def risk(df):
            # Synthetic evaluator used only to test planner mechanics.
            return {"attack_score": 0.2 if (df["metadata"] == "masked").all() else 0.9,
                    "attack_type": "synthetic", "model": "test"}

        def protect(df):
            out = df.copy()
            out["metadata"] = "masked"
            return out

        candidate = PlannerCandidate("mask_metadata", ("metadata",), protect)
        planner = ProtectionPlanner(
            [candidate], risk, privacy_weight=1.0, utility_weight=0.0,
            max_iterations=1,
        )
        result = planner.run(self.df)
        self.assertEqual(result.history[-1]["selected_candidate"], "mask_metadata")
        self.assertAlmostEqual(result.history[-1]["attack_score"], 0.2)
        self.assertEqual(result.stop_reason, "max_iterations_reached")

    def test_utility_budget_can_reject_candidate(self):
        def risk(df):
            return {"attack_score": 0.1}

        def protect(df):
            out = df.copy()
            out["metadata"] = "changed"
            return out

        candidate = PlannerCandidate("mask_metadata", ("metadata",), protect)
        planner = ProtectionPlanner(
            [candidate], risk, utility_budget=0.0, max_iterations=1,
        )
        result = planner.run(self.df)
        self.assertEqual(result.stop_reason, "no_candidate_within_utility_budget")
        self.assertIsNone(result.history[-1]["selected_candidate"])

    def test_target_stopping(self):
        planner = ProtectionPlanner(
            [PlannerCandidate("identity", ("metadata",), lambda df: df)],
            lambda df: {"attack_score": 0.1},
            target_attack_score=0.1,
        )
        result = planner.run(self.df)
        self.assertEqual(result.stop_reason, "target_attack_score_reached")
        self.assertEqual(len(result.history), 1)

    def test_no_improvement_stops(self):
        candidate = PlannerCandidate("identity", ("metadata",), lambda df: df)
        planner = ProtectionPlanner([candidate], lambda df: {"attack_score": 0.8}, max_iterations=3)
        result = planner.run(self.df)
        self.assertEqual(result.stop_reason, "no_objective_improvement")

    def test_history_contains_risk_fields(self):
        candidate = PlannerCandidate("mask", ("metadata",), lambda df: df)
        planner = ProtectionPlanner([candidate], lambda df: {
            "attack_score": 0.8,
            "attack_type": "metadata",
            "model": "metadata_attacker",
            "confidence": 0.7,
            "important_features": ["location_region"],
            "modalities": ["metadata"],
            "metrics": {"macro_f1": 0.8},
        })
        result = planner.run(self.df)
        self.assertIn("attack_type", result.history[0])
        self.assertIn("important_features", result.history[0])
        self.assertIn("modalities", result.history[0])
        self.assertIn("confidence", result.history[0])
        self.assertIn("model", result.history[0])


if __name__ == "__main__":
    unittest.main()
