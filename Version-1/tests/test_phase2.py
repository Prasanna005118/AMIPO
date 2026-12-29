import unittest
import numpy as np
from sklearn.model_selection import train_test_split
from src.data.synthetic import generate_synthetic_dataset
from src.attackers.stylometric import StylometricAttacker


class TestPhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generate_synthetic_dataset(8, 10, 42)
        cls.train, cls.test = train_test_split(cls.df, test_size=0.25, random_state=42, stratify=cls.df["user_id"])

    def test_fit_predict(self):
        attacker = StylometricAttacker(mode="hybrid", max_features=1000)
        attacker.fit(self.train["text"], self.train["user_id"])
        pred = attacker.predict(self.test["text"])
        self.assertEqual(len(pred), len(self.test))
        self.assertTrue(set(pred).issubset(set(self.train["user_id"])))

    def test_probabilities(self):
        attacker = StylometricAttacker(mode="hybrid", max_features=1000)
        attacker.fit(self.train["text"], self.train["user_id"])
        proba = attacker.predict_proba(self.test["text"])
        self.assertEqual(proba.shape, (len(self.test), self.train["user_id"].nunique()))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_metrics(self):
        attacker = StylometricAttacker(mode="hybrid", max_features=1000)
        attacker.fit(self.train["text"], self.train["user_id"])
        metrics = attacker.evaluate(self.test["text"], self.test["user_id"], top_k=3)
        for key in ("accuracy", "macro_f1", "precision", "recall", "roc_auc", "top_3_accuracy"):
            self.assertIn(key, metrics)
            self.assertIsNotNone(metrics[key])

    def test_feature_importance(self):
        attacker = StylometricAttacker(mode="hybrid", max_features=1000)
        attacker.fit(self.train["text"], self.train["user_id"])
        importance = attacker.get_feature_importance()
        self.assertGreater(len(importance), 0)
        self.assertIn("feature", importance[0])
        self.assertIn("importance", importance[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
