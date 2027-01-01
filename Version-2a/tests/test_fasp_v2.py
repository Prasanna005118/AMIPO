import unittest
from unittest.mock import patch
from types import SimpleNamespace

import pandas as pd

from protectors.research.fasp_v2 import FASPConfig, FeatureAwareStylometricProtector
import protectors.research.fasp_v2 as fasp_module


def make_profiles():
    rows = []
    for identity in range(1, 5):
        rows.extend([
            {"identity_id": f"id_{identity}", "platform": "instagram", "split": "train",
             "bio": "creative ideas and projects for everyone", "username": f"user_{identity}"},
            {"identity_id": f"id_{identity}", "platform": "twitter", "split": "train",
             "bio": "creative ideas and projects for everyone", "username": f"user_{identity}"},
        ])
    rows.append({
        "identity_id": "validation_id", "platform": "instagram", "split": "validation",
        "bio": "unusualword appears in this validation profile", "username": "validation_user",
    })
    return pd.DataFrame(rows)


def make_protector(**overrides):
    values = {
        "min_token_support": 2, "min_vulnerability": 0.0,
        "min_word_length": 4, "max_replacements": 2,
        "max_replacement_fraction": 0.5, "min_bio_length": 10,
        "require_word_sense": True,
    }
    values.update(overrides)
    # Unit tests isolate protector logic from optional NLTK corpus downloads.
    with patch.object(fasp_module, "stopwords", SimpleNamespace(words=lambda _language: [])):
        return FeatureAwareStylometricProtector(config=FASPConfig(**values))


class TestFASPv2(unittest.TestCase):
    def setUp(self):
        self.profiles = make_profiles()
        self.protector = make_protector()
        self.protector.fit(self.profiles)

    def test_fit_uses_training_split_only(self):
        self.assertIn("creative", self.protector.vulnerability_scores)
        self.assertNotIn("unusualword", self.protector.vulnerability_scores)

    def test_fit_records_training_identity_count(self):
        self.assertEqual(self.protector.train_identity_count, 4)

    def test_transform_requires_fit(self):
        with self.assertRaises(RuntimeError):
            make_protector().transform_one("creative ideas for everyone")

    def test_transform_preserves_non_bio_columns_and_order(self):
        with patch("protectors.research.fasp_v2.pos_tag",
                   side_effect=lambda words: [(word, "NN") for word in words]), \
             patch.object(self.protector, "_candidate_replacements", return_value=[]):
            transformed = self.protector.transform(self.profiles)
        non_bio = [c for c in self.profiles.columns if c != "bio"]
        pd.testing.assert_frame_equal(self.profiles[non_bio], transformed[non_bio])
        self.assertEqual(len(transformed), len(self.profiles))
        self.assertTrue(transformed.index.equals(self.profiles.index))

    def test_proper_nouns_are_not_replaced(self):
        self.protector.vulnerability_scores["creative"] = 0.9
        with patch("protectors.research.fasp_v2.pos_tag", return_value=[("Creative", "NNP")]), \
             patch.object(self.protector, "_candidate_replacements", return_value=["Imaginative"]):
            transformed, audit = self.protector.transform_one(
                "Creative director at Example Company", row_position=0, platform="instagram"
            )
        self.assertEqual(transformed, "Creative director at Example Company")
        self.assertEqual(audit, [])

    def test_replacement_is_deterministic(self):
        self.protector.vulnerability_scores["creative"] = 0.9
        text = "creative ideas for everyone"
        tags = [("creative", "JJ"), ("ideas", "NNS"), ("for", "IN"), ("everyone", "NN")]
        with patch("protectors.research.fasp_v2.pos_tag", return_value=tags), \
             patch.object(self.protector, "_candidate_replacements", return_value=["imaginative"]):
            first = self.protector.transform_one(text, row_position=7, platform="instagram")
            second = self.protector.transform_one(text, row_position=7, platform="instagram")
        self.assertEqual(first, second)
        self.assertNotEqual(first[0], text)
        self.assertTrue(first[1])

    def test_no_candidate_means_no_replacement(self):
        self.protector.vulnerability_scores["creative"] = 0.9
        tags = [("creative", "JJ"), ("ideas", "NNS"), ("for", "IN"), ("everyone", "NN")]
        with patch("protectors.research.fasp_v2.pos_tag", return_value=tags), \
             patch.object(self.protector, "_candidate_replacements", return_value=[]):
            transformed, audit = self.protector.transform_one(
                "creative ideas for everyone", row_position=1, platform="instagram"
            )
        self.assertEqual(transformed, "creative ideas for everyone")
        self.assertEqual(audit, [])


if __name__ == "__main__":
    unittest.main()
