"""Group-aware training for TF-IDF, Naive Bayes, and Logistic Regression."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import tokenize_for_language_id


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleu_labeled.csv"
MODEL_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42


def split_records(
    records: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows by connected group, keeping related rows on one side.

    StratifiedGroupKFold balances language labels while respecting groups. A
    five-fold split gives approximately 20 percent of groups to the test set.
    """
    required = {"text", "language", "split_group_id"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    data = records.dropna(subset=["text", "language", "split_group_id"]).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data = data[data["text"].ne("")]
    if not set(data["language"].unique()).issubset({"english", "urdu"}):
        raise ValueError("language values must be 'english' or 'urdu'")
    if data["language"].nunique() != 2:
        raise ValueError("training data must contain both English and Urdu labels")

    n_splits = round(1 / test_size)
    if n_splits < 2 or data["split_group_id"].nunique() < n_splits:
        raise ValueError("not enough distinct split groups for the requested test size")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_indices, test_indices = next(
        splitter.split(data["text"], data["language"], groups=data["split_group_id"])
    )
    train_data = data.iloc[train_indices].copy().reset_index(drop=True)
    test_data = data.iloc[test_indices].copy().reset_index(drop=True)

    train_groups = set(train_data["split_group_id"])
    test_groups = set(test_data["split_group_id"])
    if train_groups & test_groups:
        raise RuntimeError("group leakage detected between training and test data")
    if set(train_data["language"].unique()) != {"english", "urdu"}:
        raise ValueError("training split must contain both language labels")
    if set(test_data["language"].unique()) != {"english", "urdu"}:
        raise ValueError("test split must contain both language labels")
    return train_data, test_data


def train_models(
    records: pd.DataFrame,
    output_dir: str | Path = MODEL_DIR,
    *,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Fit training-only TF-IDF and both classifiers, then save artifacts."""
    train_data, test_data = split_records(
        records,
        test_size=test_size,
        random_state=random_state,
    )

    # The vectorizer learns its vocabulary from training text only.
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_for_language_id,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(train_data["text"])
    train_labels = train_data["language"]

    classifiers = {
        "naive_bayes": MultinomialNB(alpha=1.0),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
        ),
    }
    for classifier in classifiers.values():
        classifier.fit(train_features, train_labels)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output_dir / "tfidf_vectorizer.joblib")
    for name, classifier in classifiers.items():
        joblib.dump(classifier, output_dir / f"{name}.joblib")

    # Save IDs and counts, not held-out text, so the separation can be audited.
    metadata = {
        "random_state": random_state,
        "test_size_target": test_size,
        "split_method": "StratifiedGroupKFold",
        "group_column": "split_group_id",
        "vectorizer_fit_on": "training_data_only",
        "train_group_ids": sorted(train_data["split_group_id"].astype(str).unique()),
        "test_group_ids": sorted(test_data["split_group_id"].astype(str).unique()),
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "train_label_counts": train_data["language"].value_counts().to_dict(),
        "test_label_counts": test_data["language"].value_counts().to_dict(),
    }
    with (output_dir / "training_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=True, indent=2)
    return metadata


def main() -> None:
    """Train models from the Phase 2 clean CSV."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clean dataset not found at {DATA_PATH}. Run python -m src.prepare_data first."
        )
    records = pd.read_csv(DATA_PATH, encoding="utf-8")
    metadata = train_models(records)
    print(f"Saved vectorizer and classifiers in {MODEL_DIR}")
    print(f"Training rows: {metadata['train_rows']:,}")
    print(f"Held-out rows: {metadata['test_rows']:,}")
    print("No performance metrics are calculated by this training script.")


if __name__ == "__main__":
    main()
