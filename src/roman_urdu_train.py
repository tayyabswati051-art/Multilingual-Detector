"""Train new four-class models without changing the original model files."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from src.roman_urdu_preprocessing import normalize_text, preprocess_for_language_id


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "roman_urdu_v1" / "labeled.csv"
MODEL_DIR = ROOT / "models" / "roman_urdu_v1"
LABEL_ORDER = ["english", "urdu_script", "roman_urdu", "mixed"]
RANDOM_STATE = 42


def build_vectorizer(*, language_aware: bool = False) -> FeatureUnion:
    """Build the word/character TF-IDF union.

    The default retains the original v1 preprocessing. The clean-evaluation
    model opts into English-only morphology and language-aware stopwords.
    Character features always use the complete normalized input so Roman Urdu
    spelling patterns remain available.
    """
    word_preprocessor = preprocess_for_language_id if language_aware else normalize_text
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=word_preprocessor, token_pattern=r"(?u)\b\w+\b",
                                 lowercase=False, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char", ngram_range=(2, 5),
                                 min_df=2, max_features=250_000, sublinear_tf=True)),
    ])


def leakage_safe_split(records: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pick a deterministic group split with all four labels in each partition."""
    groups = records["split_group_id"].astype(str).to_numpy()
    labels = records["language"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=160, test_size=0.20, random_state=RANDOM_STATE)
    full_dist = records["language"].value_counts(normalize=True)
    best = None
    best_score = float("inf")
    for train_idx, test_idx in splitter.split(records, labels, groups):
        if set(labels[train_idx]) != set(LABEL_ORDER) or set(labels[test_idx]) != set(LABEL_ORDER):
            continue
        test_dist = pd.Series(labels[test_idx]).value_counts(normalize=True)
        score = sum(abs(float(test_dist.get(label, 0)) - float(full_dist.get(label, 0))) for label in LABEL_ORDER)
        if score < best_score:
            best, best_score = (train_idx, test_idx), score
    if best is None:
        raise ValueError("Could not form a grouped split containing all four labels")
    train_idx, test_idx = best
    train_groups, test_groups = set(groups[train_idx]), set(groups[test_idx])
    if train_groups & test_groups:
        raise AssertionError("split_group_id leaked across partitions")
    # Also make original CLEU pair boundary explicit.
    pair = records["pair_id"].fillna("").astype(str).to_numpy()
    train_pairs = set(pair[train_idx]) - {""}
    test_pairs = set(pair[test_idx]) - {""}
    if train_pairs & test_pairs:
        raise AssertionError("original pair_id leaked across partitions")
    info = {"random_state": RANDOM_STATE, "test_fraction_requested": 0.20,
            "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
            "train_groups": len(train_groups), "test_groups": len(test_groups),
            "groups_crossing_boundary": 0, "cleu_pairs_crossing_boundary": 0,
            "train_label_counts": pd.Series(labels[train_idx]).value_counts().to_dict(),
            "test_label_counts": pd.Series(labels[test_idx]).value_counts().to_dict(),
            "distribution_deviation_l1": best_score}
    return train_idx, test_idx, info


def train() -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Prepared data missing: {DATA_PATH}; run src.prepare_roman_urdu_data first")
    records = pd.read_csv(DATA_PATH, dtype={"text": "string", "split_group_id": "string"}).fillna({"pair_id": ""})
    if set(records["language"].unique()) != set(LABEL_ORDER):
        raise ValueError("Expected exactly the four documented language labels")
    train_idx, test_idx, split_info = leakage_safe_split(records)
    x_train, y_train = records.iloc[train_idx]["text"].astype(str), records.iloc[train_idx]["language"]
    x_test, y_test = records.iloc[test_idx]["text"].astype(str), records.iloc[test_idx]["language"]

    # Vocabulary and IDF weights are learned on training text only.
    vectorizer = build_vectorizer()
    x_train_features = vectorizer.fit_transform(x_train)
    x_test_features = vectorizer.transform(x_test)
    nb = MultinomialNB(alpha=0.5, fit_prior=False)
    lr = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)
    nb.fit(x_train_features, y_train, sample_weight=compute_sample_weight("balanced", y_train))
    lr.fit(x_train_features, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(nb, MODEL_DIR / "naive_bayes.joblib")
    joblib.dump(lr, MODEL_DIR / "logistic_regression.joblib")
    # Stable row IDs let evaluation reload only test rows from the source CSV.
    split = pd.DataFrame({"row_id": np.arange(len(records)), "split": "train"})
    split.loc[test_idx, "split"] = "test"
    split["split_group_id"] = records["split_group_id"].astype(str)
    split["pair_id"] = records["pair_id"].fillna("").astype(str)
    split.to_csv(MODEL_DIR / "split_manifest.csv", index=False)
    metadata = {"labels": LABEL_ORDER, "data_path": "data/processed/roman_urdu_v1/labeled.csv",
                "training_only_vectorizer_fit": True, "models": ["MultinomialNB", "LogisticRegression"],
                "feature_description": "Word 1-2 grams plus character 2-5 grams; nonnegative TF-IDF.",
                "class_balance": "Logistic Regression uses class_weight=balanced; Naive Bayes uses balanced sample weights and equal class priors.",
                "split": split_info}
    (MODEL_DIR / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = train()
    print(json.dumps(result, indent=2))
