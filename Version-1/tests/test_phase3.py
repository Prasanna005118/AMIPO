import unittest
import numpy as np
from sklearn.model_selection import train_test_split

from src.data.synthetic import generate_synthetic_dataset
from src.attackers.metadata import MetadataAttacker
from src.attackers.temporal import TemporalBehaviorAttacker


class TestPhase3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic_dataset(8, 10, 42)
        cls.train, cls.test = train_test_split(
            cls.df,
            test_size=0.25,
            random_state=42,
            stratify=cls.df["user_id"],
        )

    def test_metadata_fit_predict(self):
        attacker = MetadataAttacker()
        attacker.fit(self.train["metadata"], self.train["user_id"])
        pred = attacker.predict(self.test["metadata"])
        self.assertEqual(len(pred), len(self.test))
        self.assertTrue(set(pred).issubset(set(self.train["user_id"])))

    def test_metadata_metrics_and_importance(self):
        attacker = MetadataAttacker()
        attacker.fit(self.train["metadata"], self.train["user_id"])
        metrics = attacker.evaluate(self.test["metadata"], self.test["user_id"], top_k=3)
        for key in ("accuracy", "macro_f1", "precision", "recall", "roc_auc", "top_3_accuracy"):
            self.assertIn(key, metrics)
            self.assertIsNotNone(metrics[key])
        importance = attacker.get_feature_importance()
        self.assertGreater(len(importance), 0)
        self.assertIn("feature", importance[0])
        self.assertIn("importance", importance[0])

    def test_temporal_fit_predict(self):
        attacker = TemporalBehaviorAttacker()
        attacker.fit(self.train[["timestamp", "behavior"]], self.train["user_id"])
        pred = attacker.predict(self.test[["timestamp", "behavior"]])
        self.assertEqual(len(pred), len(self.test))
        self.assertTrue(set(pred).issubset(set(self.train["user_id"])))

    def test_temporal_probabilities_and_metrics(self):
        attacker = TemporalBehaviorAttacker()
        X_train = self.train[["timestamp", "behavior"]]
        X_test = self.test[["timestamp", "behavior"]]
        attacker.fit(X_train, self.train["user_id"])
        proba = attacker.predict_proba(X_test)
        self.assertEqual(proba.shape, (len(self.test), self.train["user_id"].nunique()))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        metrics = attacker.evaluate(X_test, self.test["user_id"], top_k=3)
        self.assertIn("accuracy", metrics)
        self.assertIn("roc_auc", metrics)
        importance = attacker.get_feature_importance()
        self.assertGreater(len(importance), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
