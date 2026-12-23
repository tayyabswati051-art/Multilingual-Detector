"""Evaluation unit tests with small synthetic data, not course model results."""

import tempfile
import unittest

import pandas as pd

from src.data import assign_split_groups
from src.evaluate import calculate_metrics, evaluate_models, select_held_out_rows
from src.train import split_records, train_models


def make_evaluation_data() -> pd.DataFrame:
    """Create separate artificial pairs for checking the evaluation code."""
    rows = []
    urdu_letters = ["\u0627", "\u0628", "\u067e", "\u062a", "\u0679", "\u062b",
                    "\u062c", "\u0686", "\u062d", "\u062e", "\u062f", "\u0688"]
    english_words = ["amber", "birch", "copper", "dahlia", "emerald", "fern",
                     "garnet", "hazel", "indigo", "juniper", "kiwi", "lilac"]
    for number, (letter, word) in enumerate(zip(urdu_letters, english_words)):
        pair_id = f"eval-pair-{number:02d}"
        rows.extend(
            [
                {"pair_id": pair_id, "language": "english", "text": f"The {word} news is clear."},
                {"pair_id": pair_id, "language": "urdu", "text": "\u0646\u0645\u0648\u0646\u06c1" + letter},
            ]
        )
    return assign_split_groups(pd.DataFrame(rows))


class EvaluationTests(unittest.TestCase):
    def test_metrics_count_abstentions_as_errors(self):
        metrics, matrix = calculate_metrics(
            ["english", "urdu", "urdu", "english"],
            ["english", "english", "insufficient", "urdu"],
        )
        self.assertEqual(metrics["accuracy"], 0.25)
        self.assertEqual(metrics["precision"], 0.25)
        self.assertEqual(metrics["recall"], 0.25)
        self.assertEqual(metrics["f1_score"], 0.25)
        self.assertEqual(metrics["abstentions"], 1)
        self.assertEqual(matrix.tolist(), [[1, 1, 0], [1, 0, 1], [0, 0, 0]])

    def test_pair_id_boundary_check_reports_crossing_pairs(self):
        records = pd.DataFrame(
            [
                {"pair_id": "same-pair", "language": "english", "text": "english one", "split_group_id": "train"},
                {"pair_id": "same-pair", "language": "urdu", "text": "\u0627\u0628\u062c", "split_group_id": "train"},
                {"pair_id": "same-pair", "language": "english", "text": "english two", "split_group_id": "test"},
                {"pair_id": "same-pair", "language": "urdu", "text": "\u062a\u062b\u062c", "split_group_id": "test"},
            ]
        )
        metadata = {
            "train_group_ids": ["train"],
            "test_group_ids": ["test"],
            "train_rows": 2,
            "test_rows": 2,
            "vectorizer_fit_on": "training_data_only",
        }
        _, checks = select_held_out_rows(records, metadata)
        self.assertEqual(checks["pair_id_overlap"], ["same-pair"])

    def test_end_to_end_evaluation_uses_saved_test_split_and_writes_reports(self):
        records = make_evaluation_data()
        with tempfile.TemporaryDirectory() as directory:
            model_dir = f"{directory}/models"
            report_dir = f"{directory}/reports"
            training_metadata = train_models(records, model_dir)
            result = evaluate_models(records, model_dir, report_dir)

            self.assertEqual(result["test_rows"], training_metadata["test_rows"])
            self.assertEqual(result["train_test_pair_id_overlap"], [])
            self.assertEqual(
                set(result["comparison"]["approach"]),
                {"Multinomial Naive Bayes", "Logistic Regression", "Rule-based baseline"},
            )
            self.assertEqual(set(result["comparison"]["test_rows"]), {training_metadata["test_rows"]})
            self.assertEqual(len(result["matrices"]), 3)
            for filename in [
                "evaluation_report.md",
                "model_comparison.csv",
                "confusion_matrix_multinomial_naive_bayes.svg",
                "confusion_matrix_logistic_regression.svg",
                "confusion_matrix_rule_based_baseline.svg",
            ]:
                with self.subTest(filename=filename):
                    self.assertTrue((result["report_dir"] / filename).exists())


if __name__ == "__main__":
    unittest.main()
