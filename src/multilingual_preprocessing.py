"""Lightweight normalization for English, Urdu script, Roman Urdu, and mixed text.

We preserve Urdu/Roman Urdu function words because short words such as ``ka``
and ``hai`` carry important language evidence. TF-IDF learns useful terms from
training data only; this module never learns vocabulary or uses test data.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

from nltk import data as nltk_data
from nltk.data import find
from nltk.stem import WordNetLemmatizer
from src.preprocessing import ENGLISH_STOPWORDS, URDU_STOPWORDS, stem_english


_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_KEEP_WORD_CHARS = re.compile(r"[^\w\s\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]", re.UNICODE)
_URDU_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")

# This small feature-routing vocabulary is separate from dataset curation.
# Ambiguous homographs such as "main" are deliberately not Roman Urdu markers.
_ROMAN_URDU_MARKERS = set(
    "aap ap apki apke apko kaise mein mujhe mujhy hain hai nahi nhi kya kia ka ki ke ko "
    "se aur bhi yeh ye woh wo tum tera meri mera raha rahi rha rhe hoon hun seekh seekhna "
    "seekhni ja jata jati kar karna kro kyun kyu jab tak ab kal aaj bhai acha achi bohat "
    "bahut zyada koi kuch allah apna apni uski unki itna itni gaya gye gaye ga gi jayenge "
    "theek ne"
    .split()
)
_ENGLISH_CUES = set(
    "i am is are was were be been being the a an this that these those you your we our "
    "they their he she it my his her what how when where why who do does did can could "
    "should would will have has had not and but because if then than to of in on at for "
    "from with about as by today yesterday tomorrow learn learning programming university "
    "library open until evening need finish assignment before class artificial intelligence "
    "changing healthcare think idea want become engineer agree go home good great hello hi "
    "please thank thanks sorry welcome everyone love nice very yes no check help call"
    .split()
)
_ENGLISH_GREETINGS = {"hello", "hi", "thanks", "thank", "please", "sorry", "welcome"}
_WORDNET_LEMMATIZER = WordNetLemmatizer()
# Keep NLTK data inside the active virtual environment. This makes the
# documented `.venv/nltk_data` installation work without source edits.
_VENV_NLTK_DATA = str(Path(sys.prefix) / "nltk_data")
if _VENV_NLTK_DATA not in nltk_data.path:
    nltk_data.path.insert(0, _VENV_NLTK_DATA)
try:
    find("corpora/wordnet")
    _WORDNET_AVAILABLE = True
except LookupError:
    try:
        find("corpora/wordnet.zip")
        _WORDNET_AVAILABLE = True
    except LookupError:
        _WORDNET_AVAILABLE = False

def normalize_text(text: str) -> str:
    """Normalize Unicode and clean URLs/noisy punctuation without transliteration."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _URL.sub(" ", text)
    text = _KEEP_WORD_CHARS.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split normalized English, Latin-script Urdu, and Urdu-script text."""
    return normalize_text(text).split()


@lru_cache(maxsize=50_000)
def lemmatize_english_token(token: str, pos: str | None = None) -> str:
    """Use NLTK WordNet for one English token; never guess a lemma offline.

    If a POS is not supplied, a small suffix heuristic chooses verb for common
    ``-ing``/``-ed`` forms and noun otherwise. ``pos`` may be supplied when
    the caller has better context, such as ``'v'`` for ``went``.
    """
    if not _WORDNET_AVAILABLE:
        raise LookupError(
            "NLTK WordNet data is required for English lemmatization. From the "
            "project root, run: .venv\\Scripts\\python.exe -m nltk.downloader "
            "-d .venv\\nltk_data wordnet (Windows), then restart the app."
        )
    if pos is None:
        pos = "v" if token.endswith(("ing", "ed")) else "n"
    try:
        return _WORDNET_LEMMATIZER.lemmatize(token, pos=pos)
    except LookupError as error:
        raise LookupError(
            "NLTK WordNet data could not be loaded. Install it with: "
            ".venv\\Scripts\\python.exe -m nltk.downloader -d "
            ".venv\\nltk_data wordnet (Windows)."
        ) from error


def _english_feature_token(token: str) -> str:
    """Apply English lemmatization then stemming to an English word."""
    lemma = lemmatize_english_token(token)
    return stem_english([lemma])[0]


def preprocess_for_language_id(text: str) -> str:
    """Build word features while keeping Urdu and Roman Urdu forms intact.

    Urdu-script stopwords are removed from Urdu tokens. Roman Urdu markers are
    preserved. English stopwords, lemmatization, and stemming are applied to
    clear English text and clear English tokens in mixed text. The vectorizer's
    separate character feature continues to see the full normalized input.
    """
    tokens = tokenize(text)
    if not tokens:
        return ""

    roman_hits = set(tokens) & _ROMAN_URDU_MARKERS
    english_hits = set(tokens) & _ENGLISH_CUES
    english_evidence = (
        not roman_hits
        or len(english_hits) >= 2
        or bool(english_hits & _ENGLISH_GREETINGS)
    )

    output = []
    for token in tokens:
        if _URDU_SCRIPT.search(token):
            if token not in URDU_STOPWORDS:
                output.append(token)
            continue

        if token in roman_hits or (roman_hits and not english_evidence):
            output.append(token)
            continue

        # In mixed input, only words with clear English evidence are modified;
        # unfamiliar Latin words stay intact to protect Roman Urdu spelling.
        if roman_hits and english_evidence and token not in english_hits:
            output.append(token)
            continue
        if token in ENGLISH_STOPWORDS:
            continue
        output.append(_english_feature_token(token))

    return " ".join(output)
