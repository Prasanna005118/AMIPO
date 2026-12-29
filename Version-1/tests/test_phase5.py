import unittest

import numpy as np
import pandas as pd

from src.attackers.multimodal import MultimodalAttacker
from src.features.multimodal import MultimodalFeatureExtractor


def make_data(users=4, rows_per_user=6):
    rows = []

    for user_index in range(users):
        user_id = f"synthetic_user_{user_index + 1:03d}"

        for row_index in range(rows_per_user):
            rows.append({
                "user_id": user_id,
                "text": (
                    f"user{user_index} writes sample text "
                    f"entry {row_index}"
                ),
                "timestamp": (
                    f"2026-01-{row_index + 1:02d} "
                    f"{8 + user_index:02d}:00:00"
                ),
                "platform": "platform_a" if row_index % 2 == 0 else "platform_b",
                "metadata": {
                    "device_family": (
                        "mobile" if user_index % 2 == 0 else "desktop"
                    ),
                    "location_region": f"region_{user_index % 2}",
                    "account_age_bucket": "new",
                },
                "interaction": {
                    "likes": float(user_index + row_index),
                    "replies": float(user_index + 1),
                    "shares": float(row_index),
                },
                "behavior": {
                    "active_hour_bucket": f"{8 + user_index:02d}",
                    "session_posts": float(row_index + 1),
                    "weekday_bias": "weekday",
                    "following_count_bucket": "low",
                },
            })

    return pd.DataFrame(rows)


class TestPhase5(unittest.TestCase):
    def setUp(self):
        self.df = make_data()

    def test_multimodal_shape(self):
        extractor = MultimodalFeatureExtractor(max_text_features=100)
        X = extractor.fit_transform(self.df)

        self.assertEqual(X.shape[0], len(self.df))
        self.assertGreater(X.shape[1], 0)
        self.assertGreater(X.nnz, 0)

    def test_all_modalities_present(self):
        extractor = MultimodalFeatureExtractor(max_text_features=100)
        extractor.fit(self.df)

        names = extractor.get_feature_names_out()

        for prefix in (
            "text.",
            "metadata.",
            "temporal.",
            "behavior.",
            "interaction.",
        ):
            self.assertTrue(
                any(name.startswith(prefix) for name in names),
                prefix,
            )

    def test_no_identity_or_platform_feature(self):
        extractor = MultimodalFeatureExtractor(max_text_features=100)
        extractor.fit(self.df)

        names = extractor.get_feature_names_out()

        self.assertFalse(any("user_id" in name for name in names))
        self.assertFalse(any(name == "platform" for name in names))

    def test_train_predict_evaluate(self):
        attacker = MultimodalAttacker(
            max_text_features=100,
            C=2.0,
            max_iter=1000,
        )

        train = self.df.groupby("user_id", group_keys=False).head(4)
        test = self.df.groupby("user_id", group_keys=False).tail(2)

        attacker.fit(train, train["user_id"])

        predictions = attacker.predict(test)
        probabilities = attacker.predict_proba(test)
        metrics = attacker.evaluate(
            test,
            test["user_id"],
            top_k=2,
        )

        self.assertEqual(len(predictions), len(test))
        self.assertEqual(probabilities.shape[0], len(test))
        self.assertEqual(probabilities.shape[1], len(attacker.classes_))
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertIn("top_2_accuracy", metrics)

    def test_feature_importance(self):
        attacker = MultimodalAttacker(
            max_text_features=100,
            C=2.0,
            max_iter=1000,
        )
        attacker.fit(self.df, self.df["user_id"])

        importance = attacker.get_feature_importance()

        self.assertGreater(len(importance), 0)
        self.assertIn("feature", importance[0])
        self.assertIn("importance", importance[0])
        self.assertTrue(
            all(np.isfinite(item["importance"]) for item in importance)
        )
    def test_attacker_name(self):
      attacker = MultimodalAttacker(
          max_text_features=100,
          C=2.0,
          max_iter=1000,
      )

      self.assertEqual(
          attacker.name,
          "multimodal_attacker",
      )

if __name__ == "__main__":
    unittest.main()
