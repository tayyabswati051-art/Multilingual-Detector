"""Synthetic checks for preprocessing behavior, not model evidence."""

import unicodedata
import unittest

from src.preprocessing import (
    clean_text,
    lemmatize_english,
    normalize_unicode,
    preprocess_text,
    remove_stopwords,
    stem_english,
    tokenize,
)


class PreprocessingTests(unittest.TestCase):
    def test_english_normalization_and_cleaning(self):
        self.assertEqual(normalize_unicode("\uff23\uff21\uff34S", "english"), "cats")
        self.assertEqual(clean_text("Hello, world!", "english"), "hello world")

    def test_urdu_normalization_preserves_script_and_normalizes_variants(self):
        value = normalize_unicode("\u064a\u064e\u0643\u0640", "urdu")
        self.assertEqual(value, "\u06cc\u06a9")
        self.assertEqual(unicodedata.normalize("NFC", value), value)

    def test_tokenization_and_language_stopwords(self):
        self.assertEqual(tokenize("This is a test.", "english"), ["this", "is", "a", "test"])
        self.assertEqual(remove_stopwords(["this", "is", "test"], "english"), ["test"])
        self.assertEqual(
            remove_stopwords(["\u06cc\u06c1", "\u06a9\u062a\u0627\u0628", "\u06c1\u06d2"], "urdu"),
            ["\u06a9\u062a\u0627\u0628"],
        )

    def test_english_stemming_and_optional_lemmatization(self):
        self.assertEqual(stem_english(["running", "studies"]), ["run", "studi"])
        result = lemmatize_english(["cars"])
        self.assertTrue(result)
        self.assertTrue(all(isinstance(word, str) for word in result))

    def test_preprocess_urdu_does_not_apply_english_stemmer(self):
        text = "\u06a9\u062a\u0627\u0628\u06cc\u06ba \u0627\u0648\u0631 \u0637\u0627\u0644\u0628 \u0639\u0644\u0645"
        self.assertEqual(
            preprocess_text(text, "urdu", stem=True),
            ["\u06a9\u062a\u0627\u0628\u06cc\u06ba", "\u0637\u0627\u0644\u0628", "\u0639\u0644\u0645"],
        )


if __name__ == "__main__":
    unittest.main()
