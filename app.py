"""Streamlit interface for the four-class language detector."""

from __future__ import annotations

import logging

import nltk
import streamlit as st
from nltk.data import find

from src.multilingual_predict import load_multilingual_artifacts, predict_multilingual


EXAMPLES = {
    "Use English example": "I am learning English language.",
    "Use Urdu example": "میں اردو زبان سیکھ رہا ہوں۔",
    "Use Roman Urdu": "Main Urdu seekh raha hoon.",
    "Use mixed example": "I am Urdu seekh raha hoon.",
}


@st.cache_resource
def ensure_wordnet():
    """Make the NLTK WordNet corpus available before loading the saved vectorizer."""
    if not nltk.download("wordnet", quiet=True):
        raise LookupError("NLTK WordNet could not be downloaded.")
    try:
        find("corpora/wordnet")
    except LookupError:
        find("corpora/wordnet.zip")
    return True


@st.cache_resource
def load_saved_models():
    """Load the saved vectorizer and Logistic Regression classifier."""
    ensure_wordnet()
    return load_multilingual_artifacts()


def main() -> None:
    """Accept text, process it, and display the detected language."""
    st.set_page_config(page_title="Multilingual Detector", page_icon="🔤")
    st.title("Multilingual Detector")
    st.write("Enter text to detect its language.")

    columns = st.columns(4)
    for column, (label, example) in zip(columns, EXAMPLES.items()):
        if column.button(label, use_container_width=True):
            st.session_state["detector_text"] = example

    text = st.text_area("Text to check", height=150, key="detector_text")

    if st.button("Detect Language", type="primary"):
        if not text.strip():
            st.warning("Please enter text.")
            return

        try:
            vectorizer, classifier = load_saved_models()
            result = predict_multilingual(text, vectorizer, classifier)
        except FileNotFoundError:
            st.error("The saved language detection model is not available.")
            return
        except LookupError:
            logging.exception("Required NLTK language resource is unavailable.")
            st.error("A required language-processing resource could not be loaded. Please try again.")
            return
        except Exception:
            logging.exception("Language detection failed.")
            st.error("The text could not be processed. Please try again.")
            return

        if result["input_type"] == "insufficient":
            st.warning("Please enter at least a few words.")
        elif result["input_type"] == "ambiguous":
            st.warning("The text is unclear. Please try a clearer sample.")
        else:
            labels = {
                "english": "English",
                "urdu_script": "Urdu",
                "roman_urdu": "Roman Urdu",
                "mixed": "Mixed",
            }
            prediction = result.get("prediction")
            if prediction in labels:
                st.success(f"Detected Language: {labels[prediction]}")
            else:
                st.warning("Language could not be detected.")


if __name__ == "__main__":
    main()
