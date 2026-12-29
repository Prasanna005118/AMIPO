from __future__ import annotations

import json
import unittest

import pandas as pd

from src.protection.candidates import ProtectionCandidate, ProtectionCandidateRegistry
from src.protection.nontext import (
    BehaviorProtector,
    MetadataProtector,
    NonTextProtectionPipeline,
    TemporalProtector,
    measure_utility,
)


class TestPhase8(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame([
            {
                "user_id": "u1",
                "text": "hello",
                "timestamp": "2026-01-01T09:47:31+00:00",
                "platform": "platform_a",
                "metadata": json.dumps({"location_region": "region_1", "device_family": "desktop", "account_age_bucket": "established"}),
                "interaction": json.dumps({"likes": 13, "replies": 3, "shares": 5}),
                "behavior": json.dumps({"session_posts": 7, "following_count_bucket": "high", "active_hour_bucket": "09", "weekday_bias": "weekday"}),
            },
            {
                "user_id": "u2",
                "text": "world",
                "timestamp": "2026-01-02T18:12:05+00:00",
                "platform": "platform_b",
                "metadata": json.dumps({"location_region": "region_3", "device_family": "mobile", "account_age_bucket": "new"}),
                "interaction": json.dumps({"likes": 2, "replies": 0, "shares": 1}),
                "behavior": json.dumps({"session_posts": 2, "following_count_bucket": "low", "active_hour_bucket": "18", "weekday_bias": "weekend"}),
            },
        ])

    def test_metadata_generalization_and_masking(self):
        p = MetadataProtector(
            mask_fields=["device_family"],
            generalize_fields={"location_region": {"region_1": "group_a", "region_3": "group_b"}},
        )
        out = p.transform(self.df.loc[0, "metadata"])
        data = json.loads(out)
        self.assertEqual(data["device_family"], "masked")
        self.assertEqual(data["location_region"], "group_a")

    def test_metadata_removal(self):
        p = MetadataProtector(remove_fields=["device_family"])
        data = json.loads(p.transform(self.df.loc[0, "metadata"]))
        self.assertNotIn("device_family", data)

    def test_timestamp_rounding(self):
        p = TemporalProtector(round_to="1h")
        out = p.transform_timestamp(self.df.loc[0, "timestamp"])
        self.assertEqual(out, "2026-01-01T09:00:00+00:00")

    def test_behavior_coarsening_and_noise(self):
        p = BehaviorProtector(numeric_buckets={"session_posts": 2}, noise_scale=0.0, seed=42)
        data = json.loads(p.transform(self.df.loc[0, "behavior"]))
        self.assertEqual(data["session_posts"], 6)

    def test_pipeline_preserves_row_count_and_schema(self):
        config = {
            "metadata": {"generalize_fields": {"location_region": "prefix"}},
            "temporal": {"round_to": "1h"},
            "behavior": {"columns": ["behavior", "interaction"], "numeric_buckets": {"likes": 5, "session_posts": 2}},
        }
        out = NonTextProtectionPipeline(config).protect(self.df)
        self.assertEqual(len(out), len(self.df))
        for column in self.df.columns:
            self.assertIn(column, out.columns)
        self.assertNotEqual(out.loc[0, "timestamp"], self.df.loc[0, "timestamp"])

    def test_candidate_registry(self):
        registry = ProtectionCandidateRegistry([
            ProtectionCandidate("metadata_only", ("metadata",), {"metadata": {"mask_fields": ["device_family"]}}),
            ProtectionCandidate("temporal_only", ("temporal",), {"temporal": {"round_to": "1h"}}),
        ])
        self.assertEqual(registry.names(), ["metadata_only", "temporal_only"])
        protected, measurements = registry.apply("metadata_only", self.df)
        self.assertEqual(len(protected), len(self.df))
        self.assertTrue(measurements)

    def test_utility_measurement(self):
        protected = self.df.copy()
        protected["timestamp"] = protected["timestamp"].map(lambda x: TemporalProtector("1h").transform_timestamp(x))
        results = measure_utility(self.df, protected, ["temporal"])
        self.assertEqual(len(results), 1)
        self.assertGreaterEqual(results[0].utility_loss, 0.0)
        self.assertEqual(results[0].rows, 2)

    def test_invalid_rounding_rejected(self):
        with self.assertRaises(ValueError):
            TemporalProtector(round_to="2h")

    def test_invalid_noise_rejected(self):
        with self.assertRaises(ValueError):
            BehaviorProtector(noise_scale=-1)


if __name__ == "__main__":
    unittest.main()
