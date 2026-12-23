"""Compatibility exports for the saved TF-IDF model's original callable paths.

The committed vectorizer was serialized before the preprocessing module was
renamed. Keep these aliases so existing model artifacts remain loadable.
"""

from src.multilingual_preprocessing import (
    lemmatize_english_token,
    normalize_text,
    preprocess_for_language_id,
    tokenize,
)

__all__ = [
    "lemmatize_english_token",
    "normalize_text",
    "preprocess_for_language_id",
    "tokenize",
]
