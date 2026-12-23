"""Transparent four-class rule baseline; this is not a machine-learning model."""

from __future__ import annotations

import re

from src.roman_urdu_data import ENGLISH_CUES, ROMAN_MARKERS


_URDU_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_LATIN = re.compile(r"[A-Za-z]")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def classify_four_class_rule(text: str) -> str:
    """Predict with visible script and marker rules; default ambiguous Latin to English."""
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    has_urdu, has_latin = bool(_URDU_SCRIPT.search(text)), bool(_LATIN.search(text))
    if has_urdu:
        return "mixed" if has_latin else "urdu_script"
    words = {word.casefold() for word in _TOKEN.findall(text)}
    urdu_hits, english_hits = words & ROMAN_MARKERS, words & ENGLISH_CUES
    if len(urdu_hits) >= 2:
        if english_hits and (len(english_hits) >= 2 or english_hits & {"hello", "hi", "please", "thanks", "thank", "sorry"}):
            return "mixed"
        return "roman_urdu"
    if not urdu_hits and len(english_hits) >= 3:
        return "english"
    # The fallback makes this a total four-class baseline, but is a known
    # weakness for short/ambiguous Latin-script Urdu.
    return "english"
