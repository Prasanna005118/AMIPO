import unittest
import numpy as np
from src.data.synthetic import generate_synthetic_dataset
from src.attackers.behavior import BehaviorAttacker
from src.attackers.cross_platform import CrossPlatformLinkabilityAttacker


class TestPhase4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic_dataset(8, 12, 42)
        cls.source = cls.df[cls.df["platform"] == "platform_a"].copy()
        cls.target = cls.df[cls.df["platform"] == "platform_b"].copy()

    def test_behavior_fit_predict(self):
        attacker = BehaviorAttacker()
        attacker.fit(self.source[["behavior", "interaction"]], self.source["user_id"])
        pred = attacker.predict(self.target[["behavior", "interaction"]])
        self.assertEqual(len(pred), len(self.target))
        self.assertTrue(set(pred).issubset(set(self.source["user_id"])))

    def test_behavior_metrics_and_importance(self):
        attacker = BehaviorAttacker()
        attacker.fit(self.source[["behavior", "interaction"]], self.source["user_id"])
        X = self.target[["behavior", "interaction"]]
        proba = attacker.predict_proba(X)
        self.assertEqual(proba.shape, (len(self.target), self.source["user_id"].nunique()))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        metrics = attacker.evaluate(X, self.target["user_id"], top_k=3)
        for key in ("accuracy", "macro_f1", "precision", "recall", "roc_auc", "top_3_accuracy"):
            self.assertIn(key, metrics)
        importance = attacker.get_feature_importance()
        self.assertGreater(len(importance), 0)

    def test_cross_platform_linkability(self):
        attacker = CrossPlatformLinkabilityAttacker(source_platform="platform_a")
        attacker.fit(self.df, self.df["user_id"])
        metrics = attacker.evaluate_cross_platform(
            self.df,
            self.df["user_id"],
            target_platform="platform_b",
            top_k=3,
        )
        for key in ("accuracy", "macro_f1", "precision", "recall", "roc_auc", "top_3_accuracy"):
            self.assertIn(key, metrics)
            self.assertIsNotNone(metrics[key])
        importance = attacker.get_feature_importance()
        self.assertGreater(len(importance), 0)
        self.assertTrue(all("platform" not in item["feature"] for item in importance))

    def test_cross_platform_excludes_platform_feature(self):
        attacker = CrossPlatformLinkabilityAttacker(source_platform="platform_a")
        attacker.fit(self.df, self.df["user_id"])
        feature_names = attacker.extractor.feature_names_
        self.assertTrue(feature_names)
        self.assertTrue(all("platform" not in name for name in feature_names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
