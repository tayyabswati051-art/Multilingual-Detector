"""Validation and ZIP/XML parsing tests with temporary synthetic examples."""

import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from src.data import assign_split_groups, load_cleu_zip, validate_records


class DataTests(unittest.TestCase):
    def test_validation_removes_blank_and_duplicate_record_ids(self):
        rows = pd.DataFrame(
            [
                {"pair_id": "1-1", "record_id": "1-1", "language": "english", "category": "near_copy", "text": " Hello "},
                {"pair_id": "1-1", "record_id": "1-1", "language": "english", "category": "near_copy", "text": "Hello"},
                {"pair_id": "2-1", "record_id": "2-1", "language": "urdu", "category": "near_copy", "text": "   "},
                {"pair_id": "3-1", "record_id": "3-1", "language": "other", "category": "near_copy", "text": "text"},
            ]
        )
        result = validate_records(rows)
        self.assertEqual(
            result[["record_id", "text"]].to_dict("records"),
            [{"record_id": "1-1", "text": "Hello"}],
        )

    def test_validation_requires_schema(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_records(pd.DataFrame({"text": ["hello"]}))

    def test_load_cleu_zip_extracts_language_pair_and_category(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <CLEU_Corpus>
          <r classification="P" id="0001-1-1">English sample</r>
          <r classification="P" id="0001P-1-1">&#1575;&#1585;&#1583;&#1608; &#1606;&#1605;&#1608;&#1606;&#1729;</r>
        </CLEU_Corpus>"""
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "cleu.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("corpus-final.xml", xml.encode("utf-8"))
            result = load_cleu_zip(archive_path)
        self.assertEqual(
            result[["pair_id", "language", "category"]].to_dict("records"),
            [
                {"pair_id": "0001-1-1", "language": "english", "category": "paraphrased_copy"},
                {"pair_id": "0001-1-1", "language": "urdu", "category": "paraphrased_copy"},
            ],
        )

    def test_load_rejects_archive_without_expected_xml(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "wrong.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("other.xml", "<root />")
            with self.assertRaisesRegex(ValueError, "corpus-final.xml"):
                load_cleu_zip(archive_path)

    def test_split_groups_link_pairs_that_share_text(self):
        rows = pd.DataFrame(
            [
                {"pair_id": "pair-a", "language": "english", "text": "Same sentence."},
                {"pair_id": "pair-a", "language": "urdu", "text": "urdu text"},
                {"pair_id": "pair-b", "language": "english", "text": " SAME SENTENCE. "},
                {"pair_id": "pair-b", "language": "urdu", "text": "other text"},
                {"pair_id": "pair-c", "language": "english", "text": "Different sentence."},
                {"pair_id": "pair-c", "language": "urdu", "text": "third text"},
            ]
        )
        grouped = assign_split_groups(rows)
        a_group = grouped.loc[grouped.pair_id == "pair-a", "split_group_id"].iloc[0]
        b_group = grouped.loc[grouped.pair_id == "pair-b", "split_group_id"].iloc[0]
        c_group = grouped.loc[grouped.pair_id == "pair-c", "split_group_id"].iloc[0]
        self.assertEqual(a_group, b_group)
        self.assertNotEqual(c_group, a_group)
        self.assertEqual(grouped.groupby("pair_id").split_group_id.nunique().max(), 1)


if __name__ == "__main__":
    unittest.main()
