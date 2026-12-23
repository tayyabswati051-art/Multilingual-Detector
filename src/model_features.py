"""Shared class labels and TF-IDF feature construction for the multilingual model."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.multilingual_preprocessing import normalize_text, preprocess_for_language_id


LABEL_ORDER = ["english", "urdu_script", "roman_urdu", "mixed"]


def build_vectorizer(*, language_aware: bool = True) -> FeatureUnion:
    """Build word and character TF-IDF features with shared preprocessing."""
    word_preprocessor = preprocess_for_language_id if language_aware else normalize_text
    return FeatureUnion([
        ("word", TfidfVectorizer(
            preprocessor=word_preprocessor,
            token_pattern=r"(?u)\b\w+\b",
            lowercase=False,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            preprocessor=normalize_text,
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=250_000,
            sublinear_tf=True,
        )),
    ])
