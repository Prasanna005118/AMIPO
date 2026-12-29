import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.persistence import save_metrics_csv
from src.evaluation.reproducibility import (
    collect_environment_info,
    dataset_sha256,
    save_reproducibility_record,
)


class TestPhase11Reproducibility(unittest.TestCase):
    def test_dataset_hash_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            path.write_text("user_id,value\nu1,1\n")
            first = dataset_sha256(path)
            second = dataset_sha256(path)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 64)

    def test_environment_record_contains_required_fields(self):
        record = collect_environment_info(seed=42)
        self.assertIn("timestamp_utc", record)
        self.assertEqual(record["random_seed"], 42)
        self.assertIn("python", record)
        self.assertIn("packages", record)
        self.assertIn("hardware", record)

    def test_environment_record_can_hash_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "data.csv"
            dataset.write_text("x\n1\n")
            record = collect_environment_info(
                seed=42,
                dataset_path=dataset,
                model_config={"model": "test"},
            )
            self.assertEqual(record["dataset"]["sha256"], dataset_sha256(dataset))
            self.assertEqual(record["model_config"]["model"], "test")

    def test_json_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            saved = save_reproducibility_record({"seed": 42}, path)
            self.assertTrue(saved.exists())
            self.assertEqual(json.loads(saved.read_text())["seed"], 42)

    def test_csv_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.csv"
            saved = save_metrics_csv(
                [{"attacker": "a", "macro_f1": 0.8}],
                path,
            )
            self.assertTrue(saved.exists())
            self.assertIn("macro_f1", saved.read_text())


if __name__ == "__main__":
    unittest.main()
