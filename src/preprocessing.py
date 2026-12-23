"""Simple, language-aware text cleaning helpers for English and Urdu."""

from __future__ import annotations

import re
import unicodedata

from nltk.stem import SnowballStemmer, WordNetLemmatizer


# A small transparent starter list. These words are written with Unicode
# escapes so the source file stays readable on Windows consoles too.
ENGLISH_STOPWORDS = frozenset(
    "a an the and or but if then is am are was were be been being do does did "
    "have has had of to in on at by for from with as about into through during "
    "it its this that these those i me my we our you your he she they them "
    "his her their who what which when where how not no".split()
)

URDU_STOPWORDS = frozenset(
    "\u0627\u0648\u0631 \u06cc\u0627 \u0644\u06cc\u06a9\u0646 \u0627\u06af\u0631 \u062a\u0648 "
    "\u06c1\u06d2 \u06c1\u06cc\u06ba \u062a\u06be\u0627 \u062a\u06be\u06cc \u062a\u06be\u06d2 "
    "\u06c1\u0648\u06ba \u06c1\u0648 \u06a9\u0648 \u06a9\u0627 \u06a9\u06cc \u06a9\u06d2 "
    "\u0633\u06d2 \u0645\u06cc\u06ba \u067e\u0631 \u06cc\u06c1 \u0648\u06c1 "
    "\u0627\u0633 \u0627\u0646 \u0627\u06cc\u06a9 \u0628\u06be\u06cc \u0646\u06c1\u06cc\u06ba "
    "\u0646\u06c1 \u062c\u0648 \u06a9\u06c1 \u062a\u06a9 \u0644\u06cc\u06d2 "
    "\u0644\u0626\u06d2 \u0646\u06d2".split()
)

_TOKEN_PATTERN = re.compile(
    r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?|"
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]+"
)
_URDU_MARKS = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_ARABIC_TO_URDU = str.maketrans(
    {"\u064a": "\u06cc", "\u0649": "\u06cc", "\u0643": "\u06a9"}
)
_STEMMER = SnowballStemmer("english")
_LEMMATIZER = WordNetLemmatizer()


def normalize_unicode(text: str, language: str) -> str:
    """Apply compatibility normalization and predictable language casing."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if language not in {"english", "urdu"}:
        raise ValueError("language must be 'english' or 'urdu'")

    normalized = unicodedata.normalize("NFKC", text)
    if language == "english":
        return normalized.casefold()

    # Remove optional vowel marks and elongation marks, and normalize common
    # Arabic-form yeh/kaf characters to their Urdu forms. Preserve Urdu script.
    return _URDU_MARKS.sub("", normalized.translate(_ARABIC_TO_URDU))


def clean_text(text: str, language: str) -> str:
    """Normalize text, retain letters/digits, and turn punctuation into spaces."""
    normalized = normalize_unicode(text, language)
    cleaned = []
    for char in normalized:
        category = unicodedata.category(char)
        if category[0] in {"L", "N", "M"} or char.isspace():
            cleaned.append(char)
        else:
            cleaned.append(" ")
    return re.sub(r"\s+", " ", "".join(cleaned)).strip()


def tokenize(text: str, language: str) -> list[str]:
    """Split cleaned text into English or Urdu-script word tokens."""
    return _TOKEN_PATTERN.findall(clean_text(text, language))


def tokenize_for_language_id(text: str) -> list[str]:
    """Tokenize unknown-language text and remove both languages' stopwords.

    This function is safe to give a TF-IDF vectorizer because it does not need
    the correct language label as an input. It keeps both Latin and Arabic-
    derived script tokens and applies the same steps at training and prediction.
    """
    tokens = _TOKEN_PATTERN.findall(clean_text(text, "english"))
    stopwords = ENGLISH_STOPWORDS | URDU_STOPWORDS
    return [token for token in tokens if token not in stopwords]


def remove_stopwords(tokens: list[str], language: str) -> list[str]:
    """Remove common function words using the project's explicit word lists."""
    if language == "english":
        stopwords = ENGLISH_STOPWORDS
    elif language == "urdu":
        stopwords = URDU_STOPWORDS
    else:
        raise ValueError("language must be 'english' or 'urdu'")
    return [token for token in tokens if token not in stopwords]


def stem_english(tokens: list[str]) -> list[str]:
    """Reduce English words with NLTK's Snowball stemmer."""
    return [_STEMMER.stem(token) for token in tokens]


def lemmatize_english(tokens: list[str]) -> list[str]:
    """Use NLTK WordNet when installed; otherwise leave words unchanged.

    WordNet is an optional NLTK data package, separate from the Python package.
    This function does not download it automatically.
    """
    try:
        return [_LEMMATIZER.lemmatize(token) for token in tokens]
    except LookupError:
        return tokens.copy()


def preprocess_text(
    text: str,
    language: str,
    *,
    remove_common_words: bool = True,
    stem: bool = False,
    lemmatize: bool = False,
) -> list[str]:
    """Run selected steps and return tokens; Urdu uses script-safe processing.

    No Urdu stemmer or lemmatizer is claimed because no verified Urdu
    morphological analyzer is available in this project environment.
    """
    if language not in {"english", "urdu"}:
        raise ValueError("language must be 'english' or 'urdu'")
    tokens = tokenize(text, language)
    if remove_common_words:
        tokens = remove_stopwords(tokens, language)
    if language == "english":
        if stem:
            tokens = stem_english(tokens)
        if lemmatize:
            tokens = lemmatize_english(tokens)
    return tokens
