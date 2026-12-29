import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.utils.model_io import load_model, load_model_metadata, save_model


class DummyEstimator:
    """Small fitted-object stand-in used only to test persistence."""

    def __init__(self):
        self.classes_ = np.array(["u0", "u1"])
        self.weights_ = np.array([1.25, -0.75])

    def predict(self, X):
        X = np.asarray(X)
        return np.where(X @ self.weights_ >= 0, "u0", "u1")


class TestModelIO(unittest.TestCase):
    def test_round_trip_preserves_object_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            original = DummyEstimator()
            X = np.array([[1.0, 0.0], [0.0, 1.0]])
            before = original.predict(X)

            save_model(
                original,
                path,
                metadata={"phase": 2, "attacker": "test_attacker", "seed": 42},
            )
            loaded = load_model(path)
            after = loaded.predict(X)

            np.testing.assert_array_equal(before, after)
            np.testing.assert_array_equal(original.classes_, loaded.classes_)
            np.testing.assert_array_equal(original.weights_, loaded.weights_)

    def test_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            save_model(DummyEstimator(), path, metadata={"phase": 5, "seed": 42})
            metadata = load_model_metadata(path)
            self.assertEqual(metadata["phase"], 5)
            self.assertEqual(metadata["seed"], 42)
            self.assertEqual(metadata["model_artifact"], "model.joblib")
            self.assertTrue(metadata["model_class"].endswith("DummyEstimator"))

    def test_missing_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_model(Path(tmp) / "missing.joblib")


if __name__ == "__main__":
    unittest.main()
