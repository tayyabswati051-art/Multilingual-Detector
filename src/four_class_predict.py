"""Prediction helpers for the active saved four-class language model."""

from __future__ import annotations

import re
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parents[1]
# The Streamlit app uses the clean-evaluation models trained with the shared
# language-aware preprocessing. Original and v1 artifacts remain preserved.
MODEL_DIR = ROOT / "models" / "roman_urdu_v1_clean_eval"
_URDU_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_LATIN = re.compile(r"[A-Za-z]")
_LETTER = re.compile(r"[A-Za-z\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_TOKEN = re.compile(r"[A-Za-z\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]+")

# Runtime evidence is deliberately separate from UCI dataset-curation rules.
# Ambiguous English homographs such as "main" are not reliable Roman Urdu cues.
_ROMAN_URDU_MARKERS = set("aap ap apki apke apko kaise mein mujhe mujhy hain hai nahi nhi kya kia ka ki ke ko se aur bhi yeh ye woh wo tum tera meri mera raha rahi rha rhe hoon hun ho ha haal yaar seekh seekhna seekhni ja jata jati kar karna kro kyun kyu jab tak ab kal aaj bhai acha achi bohat bahut zyada koi kuch allah apna apni uski unki itna itni gaya gye gaye ga gi jayenge theek ne".split())
_ENGLISH_CUES = set("i am is are was were be been being the a an this that these those you your we our they their he she it my his her what how when where why who do does did can could should would will have has had not and but because if then than to of in on at for from with about as by today yesterday tomorrow learn learning programming university library open until evening need finish assignment before class artificial intelligence changing healthcare think idea want become engineer agree go home good great hello hi please thank thanks sorry welcome everyone love nice very yes no check help call".split())
_ENGLISH_GREETINGS = {"hello", "hi", "thanks", "thank", "please", "sorry", "welcome"}
_MIN_LETTERS = 3
_SHORT_CONTEXT_TOKEN_LIMIT = 3  # Four-word inputs are eligible for model prediction.


def _tokens(text: str) -> list[str]:
    """Return case-folded Latin and Urdu-script word tokens."""
    return [token.casefold() for token in _TOKEN.findall(text)]


def _evidence(text: str) -> tuple[list[str], set[str], set[str], bool, bool]:
    tokens = _tokens(text)
    words = set(tokens)
    roman_hits = words & _ROMAN_URDU_MARKERS
    english_hits = words & _ENGLISH_CUES
    has_urdu_script = bool(_URDU_SCRIPT.search(text))
    has_latin = bool(_LATIN.search(text))
    return tokens, roman_hits, english_hits, has_urdu_script, has_latin


def _lexical_prediction(text: str) -> tuple[str | None, str | None]:
    """Make only decisions supported by explicit language evidence."""
    tokens, roman_hits, english_hits, has_urdu_script, has_latin = _evidence(text)

    if has_urdu_script:
        if not has_latin:
            return "urdu_script", "Urdu script detected; this is a script-based rule, not an ML prediction."
        # Latin text beside Urdu script can be Roman Urdu rather than English.
        if english_hits:
            return "mixed", "Urdu script and English-language cues were both found."
        return None, "Mixed scripts alone do not prove that both languages are present."

    # Two separate Roman Urdu markers provide more evidence than a single
    # ambiguous word. A clear English cue plus those markers indicates mixing.
    if len(roman_hits) >= 2:
        if (len(english_hits) >= 2 or english_hits & _ENGLISH_GREETINGS):
            return "mixed", "English and Roman Urdu word cues were both found."
        return "roman_urdu", "Multiple Roman Urdu word cues were found."

    if not roman_hits and len(english_hits) >= 2:
        return "english", "Multiple English word cues were found without Roman Urdu markers."

    return None, None


def input_type(text: str) -> str:
    """Return insufficient, ambiguous, mixed, or ready for prediction."""
    if not isinstance(text, str) or len(_LETTER.findall(text)) < _MIN_LETTERS:
        return "insufficient"

    tokens, roman_hits, english_hits, has_urdu_script, has_latin = _evidence(text)
    if not tokens:
        return "insufficient"

    lexical_label, _ = _lexical_prediction(text)
    if lexical_label == "mixed":
        return "mixed"
    if lexical_label is not None:
        return "ready"

    # A single Latin word has no sentence context, even when it looks like a
    # familiar Urdu or English marker. Short multiword text can still pass if
    # the lexical rules found enough language evidence above.
    if has_latin and not has_urdu_script and len(tokens) == 1:
        return "ambiguous"
    if has_urdu_script and has_latin:
        return "ambiguous"
    if len(tokens) <= _SHORT_CONTEXT_TOKEN_LIMIT:
        return "ambiguous"
    return "ready"


def load_roman_urdu_models(model_dir: str | Path = MODEL_DIR):
    """Load the active four-class vectorizer and Logistic Regression model."""
    model_dir = Path(model_dir)
    files = ["tfidf_vectorizer.joblib", "logistic_regression.joblib"]
    missing = [name for name in files if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing clean-evaluation models in {model_dir}: {', '.join(missing)}")
    return tuple(joblib.load(model_dir / name) for name in files)


def _result(input_kind: str, prediction: str | None, source: str, note: str,
            confidence: float | None = None) -> dict:
    """Build a stable response shape for the app and existing callers."""
    return {"input_type": input_kind, "prediction": prediction, "confidence": confidence,
            "decision_source": source, "note": note}


def predict_four_class(text: str, vectorizer, logistic_regression) -> dict:
    """Return a lexical, model, ambiguous, or insufficient prediction result.

    Existing response keys remain available. ``decision_source`` identifies
    whether the selected result came from a rule or the trained classifier.
    """
    kind = input_type(text)
    if kind == "insufficient":
        return _result(kind, None, "input_check", "Enter more text to identify a language.")
    if kind == "ambiguous":
        return _result(kind, None, "ambiguous", "This short text does not contain enough language evidence. Please add context.")

    lexical_label, lexical_note = _lexical_prediction(text)
    if lexical_label == "mixed":
        return _result("mixed", "mixed", "lexical_rule", lexical_note or "Both languages have lexical evidence.")
    if lexical_label is not None:
        return _result("ready", lexical_label, "lexical_rule", lexical_note or "A language-specific rule was used.")

    features = vectorizer.transform([text])
    label = str(logistic_regression.predict(features)[0])
    probabilities = None
    classes: list[str] = []
    if hasattr(logistic_regression, "predict_proba") and hasattr(logistic_regression, "classes_"):
        probabilities = logistic_regression.predict_proba(features)[0]
        classes = list(map(str, logistic_regression.classes_))

    tokens, roman_hits, english_hits, has_urdu_script, _ = _evidence(text)
    # Four or more words provide enough context to return the classifier's
    # best class instead of blocking the user with an ambiguity message.
    if len(tokens) < 4:
        if label == "mixed" and not (has_urdu_script and english_hits or len(roman_hits) >= 2 and english_hits):
            return _result("ambiguous", None, "ambiguous",
                           "The model suggested Mixed, but the text lacks clear evidence for both languages. Please add context.")
        if label == "roman_urdu" and len(roman_hits) < 2:
            return _result("ambiguous", None, "ambiguous",
                           "The model suggested Roman Urdu, but the text lacks enough Roman Urdu markers. Please add context.")
        if label == "urdu_script" and not has_urdu_script:
            return _result("ambiguous", None, "ambiguous",
                           "The model suggested Urdu script for Latin-only text. Please add context.")

    confidence = None
    if probabilities is not None and label in classes:
        confidence = float(probabilities[classes.index(label)])
    note = "Roman Urdu spelling varies widely; this is a model prediction." if label == "roman_urdu" else None
    return _result("ready", label, "model", note or "Prediction from Logistic Regression.", confidence)
