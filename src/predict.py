"""Load trained artifacts and predict supported input types."""

from __future__ import annotations

from pathlib import Path

import joblib

from src.baseline import classify_with_rules


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def load_models(model_dir: str | Path = MODEL_DIR) -> tuple:
    """Load the fitted vectorizer and both saved classifiers."""
    model_dir = Path(model_dir)
    required_files = [
        "tfidf_vectorizer.joblib",
        "naive_bayes.joblib",
        "logistic_regression.joblib",
    ]
    missing = [name for name in required_files if not (model_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files in {model_dir}: {', '.join(missing)}. "
            "Run python -m src.train first."
        )
    vectorizer = joblib.load(model_dir / required_files[0])
    naive_bayes = joblib.load(model_dir / required_files[1])
    logistic_regression = joblib.load(model_dir / required_files[2])
    return vectorizer, naive_bayes, logistic_regression


def predict_text(text: str, vectorizer, naive_bayes, logistic_regression) -> dict:
    """Return model predictions or mark mixed/too-short text appropriately."""
    input_type = classify_with_rules(text)
    result = {
        "input_type": input_type,
        "naive_bayes": None,
        "logistic_regression": None,
        "rule_based": input_type,
        "note": None,
    }
    if input_type == "insufficient":
        result["note"] = "Enter a longer text sample with at least three letters."
        return result
    if input_type == "mixed":
        result["note"] = "The sample uses both Latin and Urdu script; single-language models were not applied."
        return result

    features = vectorizer.transform([text])
    result["naive_bayes"] = str(naive_bayes.predict(features)[0])
    result["logistic_regression"] = str(logistic_regression.predict(features)[0])
    if input_type == "english":
        result["note"] = "Latin-script Roman Urdu may be mistaken for English."
    return result


def predict_from_saved_models(text: str, model_dir: str | Path = MODEL_DIR) -> dict:
    """Convenience function for loading artifacts and classifying one sample."""
    vectorizer, naive_bayes, logistic_regression = load_models(model_dir)
    return predict_text(text, vectorizer, naive_bayes, logistic_regression)


def predict_selected_model(
    text: str,
    selected_model: str,
    vectorizer,
    naive_bayes,
    logistic_regression,
) -> dict:
    """Return the selected model's prediction and supported probability estimate.

    Mixed and insufficient input are identified by the separate script-based
    rule before a language classifier runs. A probability is shown only when
    the chosen classifier implements predict_proba and exposes its classes.
    """
    input_type = classify_with_rules(text)
    if input_type == "insufficient":
        return {
            "input_type": input_type,
            "prediction": None,
            "confidence": None,
            "note": "Enter a longer text sample with at least three letters.",
        }
    if input_type == "mixed":
        return {
            "input_type": input_type,
            "prediction": None,
            "confidence": None,
            "note": "The sample uses both Latin and Urdu script; the selected language model was not applied.",
        }

    model_choices = {
        "Naive Bayes": naive_bayes,
        "Logistic Regression": logistic_regression,
    }
    if selected_model not in model_choices:
        raise ValueError("selected_model must be 'Naive Bayes' or 'Logistic Regression'")

    classifier = model_choices[selected_model]
    features = vectorizer.transform([text])
    prediction = str(classifier.predict(features)[0])
    confidence = None
    if hasattr(classifier, "predict_proba") and hasattr(classifier, "classes_"):
        probabilities = classifier.predict_proba(features)[0]
        class_names = [str(label) for label in classifier.classes_]
        if prediction in class_names:
            confidence = float(probabilities[class_names.index(prediction)])

    note = None
    if input_type == "english":
        note = "Latin-script Roman Urdu may be mistaken for English."
    return {
        "input_type": input_type,
        "prediction": prediction,
        "confidence": confidence,
        "note": note,
    }
