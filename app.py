"""Streamlit interface for the separately trained four-class model."""

from __future__ import annotations

import streamlit as st

from src.four_class_predict import load_roman_urdu_models, predict_four_class


ENGLISH_EXAMPLE = "The university library is open until eight this evening."
URDU_EXAMPLE = "\u06cc\u0648\u0646\u06cc\u0648\u0631\u0633\u0679\u06cc \u06a9\u06cc \u0644\u0627\u0626\u0628\u0631\u06cc \u0622\u062c \u0634\u0627\u0645 \u0622\u0679 \u0628\u062c\u06d2 \u062a\u06a9 \u06a9\u06be\u0644\u06cc \u06c1\u06d2\u06d4"
ROMAN_URDU_EXAMPLE = "Mujhe Python seekhni hai"
MIXED_EXAMPLE = "Hello, aap kaise hain?"
PAGE_STYLE = """
<style>
    .stApp {
        background: linear-gradient(180deg, #f5f8ff 0%, #ffffff 38%);
    }
    .block-container {
        max-width: 920px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1 {
        color: #172b4d;
        letter-spacing: -0.035em;
    }
    [data-testid="stSidebar"] {
        background: #f0f4fa;
    }
    .intro {
        color: #526179;
        font-size: 1.05rem;
        margin-top: -0.3rem;
        margin-bottom: 1.5rem;
    }
    .confidence-note {
        color: #526179;
        font-size: 0.88rem;
    }
</style>
"""


@st.cache_resource
def load_saved_models():
    """Load the active clean-evaluation models once per app session."""
    return load_roman_urdu_models()


def set_example(text: str) -> None:
    """Place one example sentence in the input box."""
    st.session_state["input_text"] = text


def show_result(result: dict) -> None:
    """Display the app's four supported input outcomes."""
    input_type = result["input_type"]
    if input_type == "insufficient":
        st.warning("Insufficient input. Enter a little more text to check its language.")
        return
    if input_type == "ambiguous":
        st.warning("This input is ambiguous. Please add a few more words so the language can be checked reliably.")
        return
    if input_type == "mixed":
        st.info("Prediction: Mixed")
        st.caption(result.get("note", "Evidence from both languages was found."))
        return

    prediction = result["prediction"]
    labels = {"english": "English", "urdu_script": "Urdu script", "roman_urdu": "Roman Urdu", "mixed": "Mixed"}
    if prediction not in labels:
        st.warning(f"Unexpected model label: {prediction}")
        return
    st.success(f"Prediction: {labels[prediction]}")

    if result.get("decision_source") == "model" and result.get("confidence") is not None:
        st.metric("Logistic Regression confidence estimate", f"{result['confidence']:.1%}")
        st.markdown(
            '<p class="confidence-note">This is the selected model\'s estimated probability '
            'for its predicted label. It is not a guarantee that the prediction is correct.</p>',
            unsafe_allow_html=True,
        )
    elif result.get("decision_source") == "lexical_rule":
        st.caption("This result came from language cues, not the selected model; no model confidence is shown.")
    else:
        st.caption("No probability estimate is available for this prediction.")
    if result.get("note"):
        st.caption(result["note"])


def main() -> None:
    """Draw the language detector and run predictions after a button click."""
    st.set_page_config(page_title="English vs Urdu Detector", page_icon="ÃƒÂ°Ã…Â¸Ã…â€™Ã‚Â", layout="wide")
    st.markdown(PAGE_STYLE, unsafe_allow_html=True)

    st.title("English and Urdu Language Detector")
    st.markdown(
        '<p class="intro">Detect English, Urdu script, Roman Urdu, or mixed text.</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Classifier")
        st.caption("Logistic Regression loads from the saved clean-evaluation model. The app does not train models.")

    st.subheader("Try an example")
    example_english, example_urdu, example_roman, example_mixed = st.columns(4)
    with example_english:
        st.button(
            "Use English example",
            use_container_width=True,
            on_click=set_example,
            args=(ENGLISH_EXAMPLE,),
        )
    with example_urdu:
        st.button(
            "Use Urdu example",
            use_container_width=True,
            on_click=set_example,
            args=(URDU_EXAMPLE,),
        )
    with example_roman:
        st.button("Use Roman Urdu", use_container_width=True, on_click=set_example, args=(ROMAN_URDU_EXAMPLE,))
    with example_mixed:
        st.button("Use mixed example", use_container_width=True, on_click=set_example, args=(MIXED_EXAMPLE,))

    st.text_area(
        "Text to check",
        key="input_text",
        height=170,
        placeholder="Type English, Urdu script, Roman Urdu, or mixed text...",
        help="A few words usually give the models more information than a single short word.",
    )
    detect_clicked = st.button("Detect Language", type="primary", use_container_width=True)

    if detect_clicked:
        text = st.session_state.get("input_text", "")
        if not text.strip():
            st.warning("Please enter some text or choose one of the examples.")
        else:
            try:
                with st.spinner("Checking the text..."):
                    vectorizer, logistic_regression = load_saved_models()
                    result = predict_four_class(text, vectorizer, logistic_regression)
                show_result(result)
            except FileNotFoundError:
                st.error("Clean-evaluation model files are missing. Run the documented training command first.")
            except Exception as error:
                st.error("The text could not be processed. Please check the input and try again.")
                st.caption(f"Details: {error}")

    st.divider()
    st.info(
        "**Roman Urdu limitation:** Latin-script Urdu spelling varies widely. Roman Urdu and "
        "mixed labels use a source-verified but weakly curated UCI subset and word-level "
        "annotations from the code-switch corpus. Real-world performance may differ."
    )
    st.caption(
        "Confidence is Logistic Regression's probability estimate, not a guarantee of correctness. "
        "Input checks and explicit language cues may provide an earlier rule-based result."
    )


if __name__ == "__main__":
    main()
