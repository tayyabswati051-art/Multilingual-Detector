"""Simple Streamlit interface for the language detector."""

from __future__ import annotations

import streamlit as st

from src.four_class_predict import load_roman_urdu_models, predict_four_class


@st.cache_resource
def load_saved_models():
    """Load the saved vectorizer and Logistic Regression classifier."""
    return load_roman_urdu_models()


def main() -> None:
    """Accept text, process it, and display the detected language."""
    st.set_page_config(page_title="Multilingual Detector", page_icon="🔤")
    st.title("Multilingual Detector")
    st.write("Enter text to detect its language.")

    text = st.text_area("Enter text", height=150)

    if st.button("Detect Language", type="primary"):
        if not text.strip():
            st.warning("Please enter text.")
            return

        try:
            vectorizer, classifier = load_saved_models()
            result = predict_four_class(text, vectorizer, classifier)
        except FileNotFoundError:
            st.error("The saved language detection model is not available.")
            return
        except Exception:
            st.error("The text could not be processed. Please try again.")
            return

        if result["input_type"] == "insufficient":
            st.warning("Please enter more text.")
        elif result["input_type"] == "ambiguous":
            st.warning("Please enter a longer text sample.")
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
