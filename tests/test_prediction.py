"""Rule and prediction input checks; these tests are not accuracy evidence."""

import unittest

from src.baseline import classify_with_rules
from src.predict import predict_text


class PredictionInputTests(unittest.TestCase):
    def test_rule_baseline_recognizes_visible_script_types(self):
        self.assertEqual(classify_with_rules("The quick brown fox."), "english")
        self.assertEqual(
            classify_with_rules("\u06cc\u06c1 \u0627\u0631\u062f\u0648 \u062c\u0645\u0644\u06c1"),
            "urdu",
        )

    def test_rule_baseline_detects_mixed_and_insufficient_text(self):
        self.assertEqual(
            classify_with_rules("Hello \u06cc\u06c1 \u062f\u0646\u06cc\u0627"),
            "mixed",
        )
        self.assertEqual(classify_with_rules("Hi"), "insufficient")
        self.assertEqual(classify_with_rules("123 !!!"), "insufficient")

    def test_predict_text_skips_models_for_mixed_or_insufficient_input(self):
        result = predict_text("hello \u06cc\u06c1 \u062f\u0646\u06cc\u0627", None, None, None)
        self.assertEqual(result["input_type"], "mixed")
        self.assertIsNone(result["naive_bayes"])
        self.assertIsNone(result["logistic_regression"])

        result = predict_text("Hi", None, None, None)
        self.assertEqual(result["input_type"], "insufficient")
        self.assertIsNotNone(result["note"])


if __name__ == "__main__":
    unittest.main()
