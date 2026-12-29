import unittest

from src.protection.text import (
    OfflineTextBackend,
    TextProtectionResult,
    TextProtector,
)


class TestPhase7(unittest.TestCase):

    def test_offline_backend_changes_supported_text(self):
        backend = OfflineTextBackend()
        original = "I really like this idea! I can't wait to start."
        protected = backend.transform(original)

        self.assertIsInstance(protected, str)
        self.assertNotEqual(original, protected)
        self.assertIn("cannot", backend.transform("I can't do this."))

    def test_empty_text(self):
        protector = TextProtector(backend="offline")
        result = protector.protect("")

        self.assertIsInstance(result, TextProtectionResult)
        self.assertEqual(result.protected_text, "")
        self.assertFalse(result.changed)
        self.assertEqual(result.cosine_similarity, 1.0)

    def test_protect_result(self):
        protector = TextProtector(backend="offline")
        result = protector.protect(
            "This is a very important idea."
        )

        self.assertIsInstance(result, TextProtectionResult)
        self.assertEqual(result.backend, "offline")
        self.assertTrue(result.changed)
        self.assertGreaterEqual(result.token_overlap, 0.0)
        self.assertLessEqual(result.token_overlap, 1.0)
        self.assertGreaterEqual(result.cosine_similarity, 0.0)
        self.assertLessEqual(result.cosine_similarity, 1.0)

    def test_batch(self):
        protector = TextProtector(backend="offline")
        texts = [
            "I really like this.",
            "This is very useful.",
            "I can't wait.",
        ]

        results = protector.protect_batch(texts)

        self.assertEqual(len(results), 3)
        self.assertTrue(
            all(
                isinstance(result, TextProtectionResult)
                for result in results
            )
        )

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            TextProtector(backend="invalid_backend")

    def test_invalid_input(self):
        protector = TextProtector(backend="offline")

        with self.assertRaises(TypeError):
            protector.transform(None)

        with self.assertRaises(TypeError):
            protector.protect(None)


if __name__ == "__main__":
    unittest.main()
