
import unittest
from unittest.mock import patch

import pandas as pd

from protectors.research.fasp_v2 import (
    FASPConfig,
    FeatureAwareStylometricProtector,
)


def make_profiles():
    rows = []

    # "creative" appears on two platforms for each of several
    # training identities, making it cross-platform recurrent.
    for identity in range(1, 5):
        rows.extend([
            {
                "identity_id": f"id_{identity}",
                "platform": "instagram",
                "split": "train",
                "bio": "creative ideas and projects for everyone",
                "username": f"user_{identity}",
            },
            {
                "identity_id": f"id_{identity}",
                "platform": "twitter",
                "split": "train",
                "bio": "creative ideas and projects for everyone",
                "username": f"user_{identity}",
            },
        ])

    # This token appears only outside the training split.
    rows.append({
        "identity_id": "validation_id",
        "platform": "instagram",
        "split": "validation",
        "bio": "unusualword appears in this validation profile",
        "username": "validation_user",
    })

    return pd.DataFrame(rows)


def make_protector(**overrides):
    config_values = {
        "min_token_support": 2,
        "min_vulnerability": 0.0,
        "min_word_length": 4,
        "max_replacements": 2,
        "max_replacement_fraction": 0.5,
        "min_bio_length": 10,
        "require_lesk_sense": True,
    }
    config_values.update(overrides)
    return FeatureAwareStylometricProtector(
        config=FASPConfig(**config_values)
    )


class TestFASPv2(unittest.TestCase):

    def setUp(self):
        self.profiles = make_profiles()
        self.protector = make_protector()
        self.protector.fit(self.profiles)

    def test_fit_uses_training_split_only(self):
        self.assertIn(
            "creative",
            self.protector.vulnerability_scores,
        )
        self.assertNotIn(
            "unusualword",
            self.protector.vulnerability_scores,
        )

    def test_fit_records_training_identity_count(self):
        self.assertEqual(
            self.protector.training_identity_count,
            4,
        )

    def test_transform_requires_fit(self):
        untrained = make_protector()
        with self.assertRaises(RuntimeError):
            untrained.transform_one("creative ideas for everyone")

    def test_transform_does_not_change_non_bio_columns(self):
        transformed = self.protector.transform(self.profiles)

        non_bio_columns = [
            column for column in self.profiles.columns
            if column != "bio"
        ]

        pd.testing.assert_frame_equal(
            self.profiles[non_bio_columns],
            transformed[non_bio_columns],
        )

    def test_proper_nouns_are_not_replaced(self):
        text = "Creative Director at Example Company"

        with patch(
            "protectors.research.fasp_v2.nltk.pos_tag",
            return_value=[
                ("Creative", "NNP"),
                ("Director", "NNP"),
                ("at", "IN"),
                ("Example", "NNP"),
                ("Company", "NNP"),
            ],
        ):
            transformed, audit = self.protector.transform_one(
                text,
                row_key="proper-noun-test",
            )

        self.assertEqual(transformed, text)
        self.assertEqual(audit, [])

    def test_title_context_is_protected(self):
        text = "creative director working with clients"

        with patch(
            "protectors.research.fasp_v2.nltk.pos_tag",
            return_value=[
                ("creative", "JJ"),
                ("director", "NN"),
                ("working", "VBG"),
                ("with", "IN"),
                ("clients", "NNS"),
            ],
        ):
            transformed, audit = self.protector.transform_one(
                text,
                row_key="title-test",
            )

        self.assertEqual(transformed, text)
        self.assertEqual(audit, [])

    def test_replacement_is_deterministic(self):
        text = "creative ideas for everyone"

        self.protector.vulnerability_scores["creative"] = 0.9

        with (
            patch(
                "protectors.research.fasp_v2.nltk.pos_tag",
                return_value=[
                    ("creative", "JJ"),
                    ("ideas", "NNS"),
                    ("for", "IN"),
                    ("everyone", "NN"),
                ],
            ),
            patch.object(
                self.protector,
                "_candidate_words",
                return_value=["imaginative"],
            ),
        ):
            first, first_audit = self.protector.transform_one(
                text,
                row_key="same-row",
            )
            second, second_audit = self.protector.transform_one(
                text,
                row_key="same-row",
            )

        self.assertEqual(first, second)
        self.assertEqual(first_audit, second_audit)
        self.assertNotEqual(first, text)

    def test_no_candidate_means_no_replacement(self):
        text = "creative ideas for everyone"

        self.protector.vulnerability_scores["creative"] = 0.9

        with (
            patch(
                "protectors.research.fasp_v2.nltk.pos_tag",
                return_value=[
                    ("creative", "JJ"),
                    ("ideas", "NNS"),
                    ("for", "IN"),
                    ("everyone", "NN"),
                ],
            ),
            patch.object(
                self.protector,
                "_candidate_words",
                return_value=[],
            ),
        ):
            transformed, audit = self.protector.transform_one(
                text,
                row_key="no-candidate",
            )

        self.assertEqual(transformed, text)
        self.assertEqual(audit, [])

    def test_transform_preserves_profile_count_and_order(self):
        transformed = self.protector.transform(self.profiles)

        self.assertEqual(len(transformed), len(self.profiles))
        self.assertTrue(transformed.index.equals(self.profiles.index))

    def test_transform_does_not_mutate_input(self):
        original = self.profiles.copy(deep=True)

        self.protector.transform(self.profiles)

        pd.testing.assert_frame_equal(
            self.profiles,
            original,
        )


if __name__ == "__main__":
    unittest.main()

