
import unittest

import pandas as pd

from protectors.research.fasp import (
    FASPConfig,
    FeatureAwareStylometricProtector,
)


class TestFASP(unittest.TestCase):

    def setUp(self):
        self.profiles = pd.DataFrame([
            {
                "identity_id": "u1",
                "platform": "a",
                "split": "train",
                "bio": "I love building software and helping people.",
            },
            {
                "identity_id": "u1",
                "platform": "b",
                "split": "train",
                "bio": "I love building software and helping people.",
            },
            {
                "identity_id": "u2",
                "platform": "a",
                "split": "train",
                "bio": "I love building software and helping people.",
            },
            {
                "identity_id": "u2",
                "platform": "b",
                "split": "train",
                "bio": "I love building software and helping people.",
            },
            {
                "identity_id": "u3",
                "platform": "a",
                "split": "train",
                "bio": "I love building software and helping people.",
            },
            {
                "identity_id": "u3",
                "platform": "b",
                "split": "train",
                "bio": "I love building software and helping people.",
            },
            {
                "identity_id": "u4",
                "platform": "a",
                "split": "test",
                "bio": "I love building software and helping people.",
            },
        ])

        self.config = FASPConfig(
            min_token_support=3,
            min_vulnerability=0.01,
            min_bio_length=10,
            max_replacements=2,
            max_replacement_fraction=0.5,
        )

        self.protector = FeatureAwareStylometricProtector(
            self.config
        ).fit(self.profiles)

    def test_fit_uses_training_only(self):
        self.assertTrue(self.protector.fitted)
        self.assertEqual(
            self.protector.support.get("love"),
            3,
        )

    def test_transform_preserves_non_text_columns(self):
        output = self.protector.transform(self.profiles)

        for column in self.profiles.columns:
            if column != "bio":
                self.assertTrue(
                    self.profiles[column].equals(output[column])
                )

    def test_protected_tokens_preserved(self):
        text = (
            "I love building software. "
            "Visit https://example.com or contact me@example.com "
            "@sample #developer"
        )

        result, _, _ = self.protector.transform_one(text, row_id=10)

        self.assertIn("https://example.com", result)
        self.assertIn("me@example.com", result)
        self.assertIn("@sample", result)
        self.assertIn("#developer", result)

    def test_deterministic(self):
        text = "I love building software and helping people."
        a = self.protector.transform_one(text, row_id=99)[0]
        b = self.protector.transform_one(text, row_id=99)[0]
        self.assertEqual(a, b)

    def test_requires_fit(self):
        protector = FeatureAwareStylometricProtector(self.config)
        with self.assertRaises(RuntimeError):
            protector.transform(self.profiles)

    def test_missing_text(self):
        result, status, _ = self.protector.transform_one(None)
        self.assertIsNone(result)
        self.assertEqual(status, "skipped")


if __name__ == "__main__":
    unittest.main()

