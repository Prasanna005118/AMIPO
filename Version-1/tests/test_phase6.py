import unittest

import numpy as np
import pandas as pd

from src.adaptive import AdaptiveAttacker, AttackPool
from src.adaptive.pool import AttackerSpec


class DummyAttacker:
    def __init__(self, score=0.5):
        self.score = score
        self.fit_called = False

    def fit(self, train_df, test_df):
        self.fit_called = True

    def evaluate(self, test_df):
        return {
            "accuracy": self.score,
            "macro_f1": self.score,
            "precision": self.score,
            "recall": self.score,
            "roc_auc": self.score,
            "top_3_accuracy": self.score,
        }

    def get_feature_importance(self):
        return [{"feature": "dummy_feature", "importance": self.score}]


class TestPhase6(unittest.TestCase):
    def _spec(self, name, score, attack_type):
        return AttackerSpec(
            name=name,
            attack_type=attack_type,
            modalities=["text"],
            factory=lambda s=score: DummyAttacker(s),
            fit_fn=lambda attacker, train_df, test_df: attacker.fit(train_df, test_df),
            evaluate_fn=lambda attacker, test_df: attacker.evaluate(test_df),
        )

    def test_registration(self):
        pool = AttackPool()
        pool.register(self._spec("weak", 0.60, "stylometric"))
        self.assertEqual(pool.names(), ["weak"])

    def test_empty_pool_rejected(self):
        with self.assertRaises(ValueError):
            AttackPool().evaluate(pd.DataFrame(), pd.DataFrame())

    def test_pool_evaluates_and_sorts(self):
        pool = AttackPool(score_metric="macro_f1")
        pool.register(self._spec("weak", 0.60, "stylometric"))
        pool.register(self._spec("strong", 0.90, "metadata"))
        results = pool.evaluate(pd.DataFrame({"user_id": ["u1"]}), pd.DataFrame({"user_id": ["u1"]}))
        self.assertEqual([r.model for r in results], ["strong", "weak"])
        self.assertAlmostEqual(results[0].attack_score, 0.90)

    def test_adaptive_report(self):
        pool = AttackPool()
        pool.register(self._spec("a", 0.70, "text"))
        pool.register(self._spec("b", 0.95, "multimodal"))
        adaptive = AdaptiveAttacker(pool)
        adaptive.evaluate_pool(pd.DataFrame(), pd.DataFrame())
        report = adaptive.risk_report()
        self.assertEqual(report["model"], "b")
        self.assertEqual(report["attack_type"], "multimodal")
        self.assertEqual(report["modalities"], ["text"])
        self.assertAlmostEqual(report["attack_score"], 0.95)


    def test_adaptive_report_preserves_tied_top_attackers(self):
        pool = AttackPool(score_metric="macro_f1")

        pool.register(self._spec("stylometric_a", 0.95, "stylometric"))
        pool.register(self._spec("metadata_a", 0.95, "metadata"))
        pool.register(self._spec("weaker", 0.80, "behavior"))

        adaptive = AdaptiveAttacker(pool)
        adaptive.evaluate_pool(pd.DataFrame(), pd.DataFrame())

        report = adaptive.risk_report()

        self.assertEqual(report["selection_status"], "tied")
        self.assertEqual(report["top_attack_count"], 2)

        self.assertIsNone(report["model"])
        self.assertIsNone(report["attack_type"])
        self.assertAlmostEqual(report["attack_score"], 0.95)

        top_models = {
            attack["model"]
            for attack in report["top_attacks"]
        }

        self.assertEqual(
            top_models,
            {"stylometric_a", "metadata_a"},
        )

        self.assertEqual(
            report["modalities"],
            ["text"],
        )

    def test_unknown_attacker_can_be_added_without_pool_changes(self):
        pool = AttackPool()
        pool.register(self._spec("existing", 0.65, "text"))
        pool.register(self._spec("new_unseen_model", 0.88, "new_modality"))
        adaptive = AdaptiveAttacker(pool)
        adaptive.evaluate_pool(pd.DataFrame(), pd.DataFrame())
        self.assertEqual(adaptive.risk_report()["model"], "new_unseen_model")


if __name__ == "__main__":
    unittest.main()
