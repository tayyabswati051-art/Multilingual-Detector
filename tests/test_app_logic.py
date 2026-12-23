"""Application prediction logic tests with small fake model objects."""

import unittest

from src.predict import predict_selected_model


class FakeVectorizer:
    def transform(self, texts):
        return texts


class FakeClassifier:
    def __init__(self, prediction, probabilities):
        self.prediction = prediction
        self.classes_ = ["english", "urdu"]
        self.probabilities = probabilities

    def predict(self, features):
        return [self.prediction]

    def predict_proba(self, features):
        return [self.probabilities]


class AppLogicTests(unittest.TestCase):
    def setUp(self):
        self.vectorizer = FakeVectorizer()
        self.naive_bayes = FakeClassifier("english", [0.87, 0.13])
        self.logistic_regression = FakeClassifier("urdu", [0.08, 0.92])

    def test_empty_or_too_short_input_is_insufficient(self):
        for text in ["", "  ", "Hi"]:
            with self.subTest(text=text):
                result = predict_selected_model(
                    text, "Naive Bayes", None, None, None
                )
                self.assertEqual(result["input_type"], "insufficient")
                self.assertIsNone(result["prediction"])
                self.assertIsNone(result["confidence"])

    def test_mixed_input_does_not_call_a_classifier(self):
        result = predict_selected_model(
            "Hello \u06cc\u06c1 \u062f\u0646\u06cc\u0627",
            "Naive Bayes",
            None,
            None,
            None,
        )
        self.assertEqual(result["input_type"], "mixed")
        self.assertIsNone(result["prediction"])
        self.assertIsNone(result["confidence"])

    def test_selected_model_returns_its_prediction_and_probability(self):
        english = predict_selected_model(
            "The university is open today.",
            "Naive Bayes",
            self.vectorizer,
            self.naive_bayes,
            self.logistic_regression,
        )
        self.assertEqual(english["prediction"], "english")
        self.assertAlmostEqual(english["confidence"], 0.87)

        urdu = predict_selected_model(
            "\u06cc\u0648\u0646\u06cc\u0648\u0631\u0633\u0679\u06cc \u06a9\u06be\u0644\u06cc \u06c1\u06d2",
            "Logistic Regression",
            self.vectorizer,
            self.naive_bayes,
            self.logistic_regression,
        )
        self.assertEqual(urdu["prediction"], "urdu")
        self.assertAlmostEqual(urdu["confidence"], 0.92)

    def test_invalid_model_choice_is_reported(self):
        with self.assertRaisesRegex(ValueError, "selected_model"):
            predict_selected_model(
                "A longer English sentence",
                "Unknown model",
                self.vectorizer,
                self.naive_bayes,
                self.logistic_regression,
            )


if __name__ == "__main__":
    unittest.main()
