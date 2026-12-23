"""Transparent script-based baseline; this is a heuristic, not machine learning."""

from __future__ import annotations

import re


_LATIN_LETTER = re.compile(r"[A-Za-z]")
_URDU_SCRIPT_LETTER = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


def classify_with_rules(
    text: str,
    *,
    min_letters: int = 3,
    mixed_threshold: float = 0.2,
) -> str:
    """Guess the input type from its visible scripts.

    Urdu-script letters and Latin letters are counted. Text with too few
    letters is insufficient. Text containing enough letters from both scripts
    is mixed. Latin-script Roman Urdu will usually be mistaken for English.
    """
    if not isinstance(text, str):
        return "insufficient"
    latin_count = len(_LATIN_LETTER.findall(text))
    urdu_count = len(_URDU_SCRIPT_LETTER.findall(text))
    total = latin_count + urdu_count
    if total < min_letters:
        return "insufficient"

    latin_share = latin_count / total
    urdu_share = urdu_count / total
    if latin_share >= mixed_threshold and urdu_share >= mixed_threshold:
        return "mixed"
    return "urdu" if urdu_count > latin_count else "english"
