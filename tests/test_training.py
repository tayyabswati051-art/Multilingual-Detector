"""Synthetic checks for group splits and saved training artifacts."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import assign_split_groups
from src.predict import load_models, predict_text
from src.train import split_records, train_models


def make_small_dataset() -> pd.DataFrame:
    """Make tiny artificial rows for code tests, not model evaluation."""
    english_tokens = [
        "amber", "birch", "copper", "dahlia", "emerald", "fern", "garnet", "hazel",
        "indigo", "juniper", "kiwi", "lilac", "maple", "nectar", "ochre", "pebble",
        "quartz", "raven", "saffron", "tulip",
    ]
    rows = []
    for number, unique_token in enumerate(english_tokens):
        pair_id = f"pair-{number:02d}"
        urdu_unique_word = "\u0646\u0645\u0648\u0646\u06c1" + chr(0x0621 + number)
        rows.extend(
            [
                {
                    "pair_id": pair_id,
                    "language": "english",
                    "text": f"The {unique_token} message brings news.",
                },
                {
                    "pair_id": pair_id,
                    "language": "urdu",
                    "text": urdu_unique_word,
                },
            ]
        )
    return assign_split_groups(pd.DataFrame(rows))


class TrainingTests(unittest.TestCase):
    def test_group_split_keeps_each_group_on_one_side(self):
        train_data, test_data = split_records(make_small_dataset())
        self.assertFalse(set(train_data.split_group_id) & set(test_data.split_group_id))
        self.assertEqual(set(train_data.language.unique()), {"english", "urdu"})
        self.assertEqual(set(test_data.language.unique()), {"english", "urdu"})

    def test_training_saves_models_and_fits_vectorizer_on_training_only(self):
        records = make_small_dataset()
        with tempfile.TemporaryDirectory() as directory:
            metadata = train_models(records, directory)
            train_groups = set(metadata["train_group_ids"])
            test_groups = set(metadata["test_group_ids"])
            self.assertFalse(train_groups & test_groups)

            vectorizer, naive_bayes, logistic_regression = load_models(directory)
            vocabulary = vectorizer.vocabulary_
            test_rows = records[records.split_group_id.isin(test_groups)]
            test_only_english_tokens = {
                word
                for text in test_rows.loc[test_rows.language == "english", "text"]
                for word in text.lower().replace(".", "").split()
                if word not in {"the", "message", "brings", "news"}
            }
            self.assertTrue(test_only_english_tokens)
            self.assertTrue(test_only_english_tokens.isdisjoint(vocabulary))
            self.assertTrue((Path(directory) / "tfidf_vectorizer.joblib").exists())
            self.assertTrue((Path(directory) / "naive_bayes.joblib").exists())
            self.assertTrue((Path(directory) / "logistic_regression.joblib").exists())
            self.assertTrue((Path(directory) / "training_metadata.json").exists())

            result = predict_text("The amber message brings news.", vectorizer, naive_bayes, logistic_regression)
            self.assertEqual(result["input_type"], "english")
            self.assertIn(result["naive_bayes"], {"english", "urdu"})
            self.assertIn(result["logistic_regression"], {"english", "urdu"})


if __name__ == "__main__":
    unittest.main()
