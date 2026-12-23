"""Safety and leakage checks for multilingual model evaluation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import hashlib
import json

import pandas as pd

import src.multilingual_eval as multilingual_eval
from src.multilingual_eval import make_group_split, prepare_clean_records, train_and_evaluate
from src.model_features import LABEL_ORDER


def _row(text, label, source_id, group_id, pair_id=""):
    return {
        "text": text,
        "language": label,
        "source": "test_source",
        "source_record_id": source_id,
        "pair_id": pair_id,
        "split_group_id": group_id,
    }


class CleanEvaluationPreparationTests(unittest.TestCase):
    def test_full_data_conflicts_exclude_entire_connected_component(self):
        rows = [
            _row("same!!!", "english", "a", "linked-a"),
            _row("same", "roman_urdu", "b", "linked-b"),
            _row("another text", "english", "c", "linked-a"),
            _row("different spelling", "mixed", "d", "standalone"),
            _row("DIFFERENT spelling!!!", "roman_urdu", "e", "other"),
        ]
        clean, excluded, audit = prepare_clean_records(pd.DataFrame(rows))

        self.assertEqual(audit["conflicting_normalized_text_key_count_full_dataset"], 2)
        self.assertEqual(audit["connected_components_with_conflicting_keys"], 2)
        self.assertEqual(audit["records_excluded_due_to_conflicting_components"], 5)
        self.assertTrue(clean.empty)
        self.assertEqual(set(excluded.exclusion_reason), {"conflicting_normalized_text"})

    def test_empty_normalized_text_is_counted_but_not_grouped_by_empty_key(self):
        rows = [
            _row("https://example.invalid", "english", "a", "url-only"),
            _row("!!!", "roman_urdu", "b", "punctuation-only"),
            _row("hello world", "english", "c", "good-a"),
            _row("another example", "roman_urdu", "d", "good-b"),
        ]
        clean, excluded, audit = prepare_clean_records(pd.DataFrame(rows))

        self.assertEqual(audit["empty_normalized_text_row_count"], 2)
        self.assertEqual(audit["connected_components_with_empty_normalized_rows"], 2)
        self.assertEqual(audit["records_excluded_due_to_empty_normalized_components"], 2)
        self.assertEqual(len(clean), 2)
        self.assertEqual(len(excluded), 2)
        self.assertEqual(excluded.multilingual_eval_group_id.nunique(), 2)

    def test_conflicts_are_counted_across_full_input_not_only_old_test_overlap(self):
        rows = [
            _row("one!", "english", "a", "a"),
            _row("one", "mixed", "b", "b"),
            _row("two!", "roman_urdu", "c", "c"),
            _row("two", "english", "d", "d"),
            _row("three!", "mixed", "e", "e"),
            _row("three", "roman_urdu", "f", "f"),
        ]
        _, _, audit = prepare_clean_records(pd.DataFrame(rows))
        self.assertEqual(audit["conflicting_normalized_text_key_count_full_dataset"], 3)


class CleanEvaluationSplitAndModelTests(unittest.TestCase):
    def _balanced_records(self):
        rows = []
        for label in LABEL_ORDER:
            for index in range(12):
                rows.append(_row(
                    f"{label.replace('_', ' ')} common sample token{index}",
                    label,
                    f"{label}-{index}",
                    f"group-{label}-{index}",
                ))
        clean, _, _ = prepare_clean_records(pd.DataFrame(rows))
        return clean

    def test_group_split_has_no_normalized_key_or_existing_pair_leakage(self):
        records = self._balanced_records()
        train_idx, test_idx, info = make_group_split(records)
        train, test = records.iloc[train_idx], records.iloc[test_idx]

        self.assertFalse(set(train.multilingual_eval_group_id) & set(test.multilingual_eval_group_id))
        self.assertFalse(set(train.model_normalized_text) & set(test.model_normalized_text))
        train_pairs = set(train.pair_id.dropna().astype(str)) - {""}
        test_pairs = set(test.pair_id.dropna().astype(str)) - {""}
        self.assertFalse(train_pairs & test_pairs)
        self.assertEqual(info["model_normalized_key_overlap_count"], 0)
        self.assertEqual(set(train.language), set(LABEL_ORDER))
        self.assertEqual(set(test.language), set(LABEL_ORDER))

    def test_new_models_and_reports_write_only_to_supplied_separate_directories(self):
        records = self._balanced_records()
        train_idx, test_idx, _ = make_group_split(records)
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp) / "clean_models"
            report_dir = Path(temp) / "clean_reports"
            result = train_and_evaluate(records, train_idx, test_idx, model_dir, report_dir)

            self.assertEqual(result["test_rows"], len(test_idx))
            self.assertIn("logistic_regression", result)
            self.assertNotIn("naive_bayes", result)
            self.assertNotIn("rule_based", result)
            self.assertTrue((model_dir / "tfidf_vectorizer.joblib").is_file())
            self.assertTrue((model_dir / "logistic_regression.joblib").is_file())
            self.assertTrue((report_dir / "evaluation.json").is_file())
            self.assertTrue((report_dir / "logistic_regression_confusion_matrix.svg").is_file())
            self.assertEqual(len(list(model_dir.iterdir())), 2)
            self.assertEqual(len(list(report_dir.iterdir())), 2)
            self.assertEqual(len(list(Path(temp).iterdir())), 2)

    def test_training_uses_saved_split_without_changing_data_or_manifest(self):
        records = self._balanced_records().copy()
        train_idx, test_idx, _ = make_group_split(records)
        records["row_id"] = records.index.astype(str)
        manifest = records[["row_id", "multilingual_eval_group_id", "model_normalized_text"]].copy()
        manifest["split"] = "train"
        manifest.loc[test_idx, "split"] = "test"

        with tempfile.TemporaryDirectory() as temp:
            data_dir = Path(temp) / "data"
            model_dir = Path(temp) / "models"
            report_dir = Path(temp) / "reports"
            data_dir.mkdir(); model_dir.mkdir(); report_dir.mkdir()
            data_path = data_dir / "clean_labeled.csv"
            manifest_path = model_dir / "split_manifest.csv"
            metadata_path = model_dir / "training_metadata.json"
            records.to_csv(data_path, index=False)
            manifest.to_csv(manifest_path, index=False)
            metadata_path.write_text(json.dumps({"split": "fixed"}), encoding="utf-8")
            data_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
            manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

            with patch.object(multilingual_eval, "DATA_DIR", data_dir), \
                 patch.object(multilingual_eval, "MODEL_DIR", model_dir), \
                 patch.object(multilingual_eval, "REPORT_DIR", report_dir):
                result = multilingual_eval.retrain_existing_multilingual_evaluation()

            self.assertEqual(result["train_rows"], len(train_idx))
            self.assertEqual(result["test_rows"], len(test_idx))
            self.assertEqual(hashlib.sha256(data_path.read_bytes()).hexdigest(), data_hash)
            self.assertEqual(hashlib.sha256(manifest_path.read_bytes()).hexdigest(), manifest_hash)
            self.assertTrue((model_dir / "tfidf_vectorizer.joblib").is_file())
            self.assertTrue((model_dir / "logistic_regression.joblib").is_file())
            self.assertFalse((model_dir / "naive_bayes.joblib").exists())
            self.assertTrue((report_dir / "evaluation.json").is_file())


if __name__ == "__main__":
    unittest.main()
