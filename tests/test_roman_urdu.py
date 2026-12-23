"""Focused tests for Roman Urdu v1 data, preprocessing, and prediction logic."""

import unittest
from unittest.mock import patch

import pandas as pd

from src.four_class_baseline import classify_four_class_rule
from src.roman_urdu_data import label_uci_text, prepare_code_switch, validate_and_group
from src.roman_urdu_evaluate import calculate_metrics
from src.four_class_predict import MODEL_DIR, input_type, predict_four_class
from src.roman_urdu_preprocessing import (
    lemmatize_english_token,
    normalize_text,
    preprocess_for_language_id,
    tokenize,
)
from src.roman_urdu_train import LABEL_ORDER, build_vectorizer, leakage_safe_split


class FakeVectorizer:
    def transform(self, texts):
        return texts


class FakeClassifier:
    classes_ = LABEL_ORDER

    def __init__(self, label):
        self.label = label

    def predict(self, features):
        return [self.label]

    def predict_proba(self, features):
        return [[0.1, 0.1, 0.7, 0.1]]


class RomanUrduDataTests(unittest.TestCase):
    def test_uci_language_markers_never_use_sentiment(self):
        self.assertEqual(label_uci_text("Mujhe Python seekhni hai"), "roman_urdu")
        self.assertEqual(label_uci_text("Hello, aap kaise hain?"), "mixed")
        self.assertEqual(label_uci_text("This is a good sentence today"), "english")
        self.assertIsNone(label_uci_text("Wah je wah"))
        self.assertIsNone(label_uci_text(None))

    def test_code_switch_sentence_labels_aggregate_observed_word_tags(self):
        frame = pd.DataFrame([
            {"sentence": "Sir ap available hu ge", "word": "Sir", "label": "ENG"},
            {"sentence": "Sir ap available hu ge", "word": "ap", "label": "URD"},
            {"sentence": "Aap ghar jao", "word": "Aap", "label": "URD"},
            {"sentence": "Aap ghar jao", "word": "ghar", "label": "URD"},
        ])
        data, _ = prepare_code_switch(frame)
        labels = dict(zip(data.text, data.language))
        self.assertEqual(labels["Sir ap available hu ge"], "mixed")
        self.assertEqual(labels["Aap ghar jao"], "roman_urdu")

    def test_incomplete_code_switch_sentence_is_excluded(self):
        frame = pd.DataFrame([
            {"sentence": "Aap ghar jao", "word": "Aap", "label": "URD"},
            {"sentence": "Aap ghar jao", "word": None, "label": "URD"},
            {"sentence": "Hello everyone", "word": "Hello", "label": "ENG"},
            {"sentence": "Hello everyone", "word": "everyone", "label": "ENG"},
        ])
        clean, stats = prepare_code_switch(frame)
        self.assertEqual(clean.text.tolist(), ["Hello everyone"])
        self.assertEqual(stats["sentences_excluded_for_missing_word"], 1)

    def test_validation_removes_invalid_conflicting_and_duplicate_rows(self):
        conflicting = pd.DataFrame([
            {"text": "  same text ", "language": "english", "source": "test", "source_record_id": "1", "pair_id": "p", "source_group_id": "g1"},
            {"text": "same text", "language": "roman_urdu", "source": "test", "source_record_id": "2", "pair_id": "q", "source_group_id": "g2"},
            {"text": "", "language": "english", "source": "test", "source_record_id": "3", "pair_id": "z", "source_group_id": "g3"},
        ])
        clean, stats = validate_and_group(conflicting)
        self.assertTrue(clean.empty)
        self.assertEqual(stats["conflicting_text_keys"], 1)

        paired = pd.DataFrame([
            {"text": "English side", "language": "english", "source": "cleu", "source_record_id": "a", "pair_id": "pair-1", "source_group_id": "pair-a"},
            {"text": "Urdu side", "language": "urdu_script", "source": "cleu", "source_record_id": "b", "pair_id": "pair-1", "source_group_id": "pair-b"},
        ])
        paired_clean, _ = validate_and_group(paired)
        self.assertEqual(paired_clean.split_group_id.nunique(), 1)
        duplicated, duplicate_stats = validate_and_group(pd.concat([paired.iloc[[0]], paired.iloc[[0]]], ignore_index=True))
        self.assertEqual(len(duplicated), 1)
        self.assertEqual(duplicate_stats["retained_rows"], 1)
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            validate_and_group(pd.DataFrame({"text": ["only text"]}))

    def test_group_split_keeps_all_labels_and_pairs_together(self):
        rows = []
        for label in LABEL_ORDER:
            for i in range(8):
                group = f"pair-{i}" if label in {"english", "urdu_script"} else f"{label}-{i}"
                rows.append({"language": label, "split_group_id": group,
                             "pair_id": f"p-{i}" if label in {"english", "urdu_script"} else ""})
        frame = pd.DataFrame(rows)
        train_idx, test_idx, info = leakage_safe_split(frame)
        self.assertFalse(set(frame.iloc[train_idx].split_group_id) & set(frame.iloc[test_idx].split_group_id))
        self.assertEqual(set(frame.iloc[test_idx].language), set(LABEL_ORDER))
        self.assertEqual(info["groups_crossing_boundary"], 0)
        self.assertEqual(info["cleu_pairs_crossing_boundary"], 0)


class RomanUrduPreprocessingTests(unittest.TestCase):
    def test_unicode_normalization_keeps_both_scripts_and_tokens(self):
        text = "\uff21\uff21\uff30\u00a0\u06a9\u06cc\u0641\u06cc"
        self.assertEqual(normalize_text(text), "aap \u06a9\u06cc\u0641\u06cc")
        self.assertEqual(tokenize(text), ["aap", "\u06a9\u06cc\u0641\u06cc"])

    def test_english_stopwords_stemming_and_lemmatization_are_applied(self):
        processed = preprocess_for_language_id("I am learning programming.").split()
        self.assertEqual(processed, ["learn", "program"])
        self.assertEqual(lemmatize_english_token("studies"), "study")
        self.assertEqual(lemmatize_english_token("running"), "run")
        self.assertEqual(lemmatize_english_token("went", pos="v"), "go")

    def test_missing_wordnet_has_a_helpful_setup_error(self):
        lemmatize_english_token.cache_clear()
        try:
            with patch("src.roman_urdu_preprocessing._WORDNET_AVAILABLE", False):
                with self.assertRaisesRegex(LookupError, "NLTK WordNet data is required"):
                    lemmatize_english_token("studies")
        finally:
            lemmatize_english_token.cache_clear()

    def test_roman_urdu_tokens_keep_their_spelling(self):
        text = "Main programming seekh raha hoon"
        self.assertEqual(preprocess_for_language_id(text), text.casefold())

    def test_urdu_script_does_not_go_through_english_morphology(self):
        text = "\u067e\u0691\u06be\u062a\u0627"
        with patch("src.roman_urdu_preprocessing._english_feature_token",
                   side_effect=AssertionError("English morphology received Urdu text")):
            self.assertEqual(preprocess_for_language_id(text), text)

    def test_urdu_stopwords_are_removed_without_english_morphology(self):
        text = "\u0645\u06cc\u06ba \u06a9\u062a\u0627\u0628 \u067e\u0691\u06be\u062a\u0627 \u06c1\u0648\u06ba"
        processed = preprocess_for_language_id(text).split()
        self.assertEqual(processed, ["\u06a9\u062a\u0627\u0628", "\u067e\u0691\u06be\u062a\u0627"])

    def test_mixed_text_keeps_roman_markers_and_processes_clear_english(self):
        processed = preprocess_for_language_id("I think yeh idea bohat acha hai.").split()
        self.assertEqual(processed, ["think", "yeh", "idea", "bohat", "acha", "hai"])

    def test_clean_eval_vectorizer_uses_shared_word_processing_and_raw_char_text(self):
        vectorizer = build_vectorizer(language_aware=True)
        parameters = vectorizer.get_params(deep=True)
        self.assertIs(parameters["word__preprocessor"], preprocess_for_language_id)
        self.assertIs(parameters["char__preprocessor"], normalize_text)


class RomanUrduPredictionTests(unittest.TestCase):
    def test_clear_language_regressions_use_general_word_cues(self):
        cases = [
            ("I am learning programming.", "english"),
            ("I need to finish my assignment before class.", "english"),
            ("\u0645\u06cc\u06ba \u067e\u0631\u0648\u06af\u0631\u0627\u0645\u0646\u06af \u0633\u06cc\u06a9\u06be \u0631\u06c1\u0627 \u06c1\u0648\u06ba\u06d4", "urdu_script"),
            ("Main programming seekh raha hoon.", "roman_urdu"),
            ("Aap kaise hain?", "roman_urdu"),
            ("I think yeh idea bohat acha hai.", "mixed"),
            ("Hello, aap kaise hain?", "mixed"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                result = predict_four_class(text, None, None)
                self.assertEqual(result["prediction"], expected)
                self.assertEqual(result["decision_source"], "lexical_rule")
                self.assertIsNone(result["confidence"])

    def test_ambiguous_single_words_request_context_without_model_call(self):
        for text in ["hai", "main", "yes", "This"]:
            with self.subTest(text=text):
                self.assertEqual(input_type(text), "ambiguous")
                result = predict_four_class(text, None, None)
                self.assertEqual(result["input_type"], "ambiguous")
                self.assertIsNone(result["prediction"])
                self.assertIsNone(result["confidence"])
                self.assertEqual(result["decision_source"], "ambiguous")

    def test_four_word_examples_are_detected_without_asking_for_more_text(self):
        cases = [
            ("hello how are you", "english"),
            ("aap kaise ho yaar", "roman_urdu"),
            ("hello kya haal ha", "mixed"),
            ("میں آج اردو زبان پڑھتا ہوں", "urdu_script"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                result = predict_four_class(text, None, None)
                self.assertEqual(result["prediction"], expected)
                self.assertNotEqual(result["input_type"], "ambiguous")
                self.assertNotEqual(result["input_type"], "insufficient")

    def test_useful_short_sentences_are_not_all_rejected(self):
        english = predict_four_class("I agree.", None, None)
        roman = predict_four_class("Aap hain.", None, None)
        unclear = predict_four_class("Perhaps later.", None, None)
        self.assertEqual(english["prediction"], "english")
        self.assertEqual(roman["prediction"], "roman_urdu")
        self.assertEqual(unclear["input_type"], "ambiguous")

    def test_insufficient_input_is_rejected(self):
        for text in ["", "  ", "Hi", "123 !!!"]:
            with self.subTest(text=text):
                result = predict_four_class(text, None, None)
                self.assertEqual(result["input_type"], "insufficient")
                self.assertIsNone(result["prediction"])
                self.assertEqual(result["decision_source"], "input_check")

    def test_mixed_script_requires_english_evidence(self):
        mixed = predict_four_class("Hello \u0627\u0631\u062f\u0648", None, None)
        unclear = predict_four_class("Aap \u0627\u0631\u062f\u0648", None, None)
        self.assertEqual(mixed["prediction"], "mixed")
        self.assertEqual(mixed["decision_source"], "lexical_rule")
        self.assertEqual(unclear["input_type"], "ambiguous")

    def test_model_source_and_probability_are_preserved_when_model_decides(self):
        model = FakeClassifier("english")
        result = predict_four_class("quartz zeta novel widget", FakeVectorizer(), model)
        self.assertEqual(result["prediction"], "english")
        self.assertEqual(result["decision_source"], "model")
        self.assertAlmostEqual(result["confidence"], 0.1)
        self.assertIn("input_type", result)  # backward-compatible response key

        mixed_model = FakeClassifier("mixed")
        result = predict_four_class("quartz zeta novel widget", FakeVectorizer(), mixed_model)
        self.assertEqual(result["input_type"], "ambiguous")
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["decision_source"], "ambiguous")

    def test_app_predictor_loads_the_clean_eval_artifact_folder(self):
        self.assertEqual(MODEL_DIR.name, "roman_urdu_v1_clean_eval")

    def test_active_model_loader_returns_vectorizer_and_logistic_regression(self):
        from src.four_class_predict import load_roman_urdu_models

        vectorizer, model = load_roman_urdu_models()
        self.assertTrue(hasattr(vectorizer, "transform"))
        self.assertEqual(set(model.classes_), set(LABEL_ORDER))

    def test_evaluation_uses_four_fixed_classes(self):
        metrics = calculate_metrics(LABEL_ORDER, LABEL_ORDER)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1_macro"], 1.0)
        self.assertEqual(len(metrics["confusion_matrix"]), 4)


if __name__ == "__main__":
    unittest.main()
