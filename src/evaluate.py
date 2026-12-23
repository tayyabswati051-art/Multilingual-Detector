"""Evaluate saved classifiers and the rule baseline on held-out rows only."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.baseline import classify_with_rules
from src.train import DATA_PATH, MODEL_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
LANGUAGE_LABELS = ["english", "urdu"]
MATRIX_LABELS = ["english", "urdu", "abstain"]
MODEL_FILES = {
    "Multinomial Naive Bayes": "naive_bayes.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}
FIGURE_NAMES = {
    "Multinomial Naive Bayes": "multinomial_naive_bayes",
    "Logistic Regression": "logistic_regression",
    "Rule-based baseline": "rule_based_baseline",
}


def load_training_metadata(model_dir: str | Path) -> dict:
    """Read saved split information without fitting or changing a model."""
    metadata_path = Path(model_dir) / "training_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Training split metadata not found: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as file:
        return json.load(file)


def select_held_out_rows(records: pd.DataFrame, metadata: dict) -> tuple[pd.DataFrame, dict]:
    """Recover the saved test rows and verify group and pair boundaries."""
    required = {"text", "language", "pair_id", "split_group_id"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {', '.join(sorted(missing))}")

    train_groups = set(metadata.get("train_group_ids", []))
    test_groups = set(metadata.get("test_group_ids", []))
    if not train_groups or not test_groups:
        raise ValueError("training metadata must contain train and test group IDs")
    if train_groups & test_groups:
        raise ValueError("training and test group IDs overlap")
    known_groups = set(records["split_group_id"].astype(str))
    if not (train_groups | test_groups).issubset(known_groups):
        raise ValueError("metadata refers to group IDs missing from the dataset")
    if metadata.get("vectorizer_fit_on") != "training_data_only":
        raise ValueError("metadata does not confirm that TF-IDF was fit on training rows only")

    normalized = records.copy()
    normalized["split_group_id"] = normalized["split_group_id"].astype(str)
    train_rows = normalized[normalized["split_group_id"].isin(train_groups)].copy()
    test_rows = normalized[normalized["split_group_id"].isin(test_groups)].copy()
    if len(train_rows) != metadata.get("train_rows"):
        raise ValueError("training row count does not match saved training metadata")
    if len(test_rows) != metadata.get("test_rows"):
        raise ValueError("held-out row count does not match saved training metadata")
    if len(train_rows) + len(test_rows) != len(normalized):
        raise ValueError("some dataset rows are not assigned to train or test metadata")
    if set(test_rows["language"].unique()) != set(LANGUAGE_LABELS):
        raise ValueError("held-out data must include both language labels")

    train_pairs = set(train_rows["pair_id"].astype(str))
    test_pairs = set(test_rows["pair_id"].astype(str))
    return test_rows.reset_index(drop=True), {
        "train_rows": train_rows.reset_index(drop=True),
        "train_group_overlap": sorted(train_groups & test_groups),
        "pair_id_overlap": sorted(train_pairs & test_pairs),
    }


def calculate_metrics(y_true: list[str], y_pred: list[str]) -> tuple[dict, np.ndarray]:
    """Calculate accuracy and macro scores; baseline abstentions count as misses."""
    normalized_predictions = [
        prediction if prediction in LANGUAGE_LABELS else "abstain" for prediction in y_pred
    ]
    accuracy = accuracy_score(y_true, normalized_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        normalized_predictions,
        labels=MATRIX_LABELS,
        average=None,
        zero_division=0,
    )
    # Average the two real languages. Abstain is a prediction outcome, not
    # a third ground-truth language.
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(np.mean(precision[:2])),
        "recall": float(np.mean(recall[:2])),
        "f1_score": float(np.mean(f1[:2])),
        "abstentions": int(sum(label == "abstain" for label in normalized_predictions)),
    }
    matrix = confusion_matrix(y_true, normalized_predictions, labels=MATRIX_LABELS)
    return metrics, matrix


def _write_confusion_matrix_svg(
    matrix: np.ndarray,
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Write a small, self-contained SVG heatmap without extra packages."""
    cell = 130
    left, top = 150, 90
    width = left + cell * len(labels) + 25
    height = top + cell * len(labels) + 75
    maximum = max(1, int(matrix.max()))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="34" text-anchor="middle" font-family="Arial" font-size="20" font-weight="bold">{escape(title)}</text>',
        f'<text x="{left + cell * len(labels) / 2}" y="{height - 15}" text-anchor="middle" font-family="Arial" font-size="15">Predicted label</text>',
        f'<text x="24" y="{top + cell * len(labels) / 2}" text-anchor="middle" font-family="Arial" font-size="15" transform="rotate(-90 24 {top + cell * len(labels) / 2})">True label</text>',
    ]
    for column, label in enumerate(labels):
        x = left + column * cell + cell / 2
        parts.append(f'<text x="{x}" y="{top - 12}" text-anchor="middle" font-family="Arial" font-size="13">{escape(label)}</text>')
    for row, label in enumerate(labels):
        y = top + row * cell + cell / 2
        parts.append(f'<text x="{left - 12}" y="{y + 5}" text-anchor="end" font-family="Arial" font-size="13">{escape(label)}</text>')
        for column in range(len(labels)):
            count = int(matrix[row, column])
            ratio = count / maximum
            red, green, blue = 255 - int(145 * ratio), 255 - int(85 * ratio), 255 - int(25 * ratio)
            x_cell, y_cell = left + column * cell, top + row * cell
            parts.append(
                f'<rect x="{x_cell}" y="{y_cell}" width="{cell}" height="{cell}" '
                f'fill="rgb({red},{green},{blue})" stroke="white" stroke-width="3"/>'
            )
            parts.append(
                f'<text x="{x_cell + cell / 2}" y="{y_cell + cell / 2 + 6}" text-anchor="middle" '
                f'font-family="Arial" font-size="22">{count:,}</text>'
            )
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def evaluate_models(
    records: pd.DataFrame,
    model_dir: str | Path = MODEL_DIR,
    report_dir: str | Path = REPORT_DIR,
) -> dict:
    """Evaluate saved models and baseline on exactly the saved held-out rows."""
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    vectorizer_path = model_dir / "tfidf_vectorizer.joblib"
    if not vectorizer_path.exists():
        raise FileNotFoundError(f"Saved TF-IDF vectorizer not found: {vectorizer_path}")
    metadata = load_training_metadata(model_dir)
    test_rows, split_check = select_held_out_rows(records, metadata)

    # Evaluation uses transform/predict only; it never fits or retrains.
    vectorizer = joblib.load(vectorizer_path)
    test_features = vectorizer.transform(test_rows["text"].astype(str))
    y_true = test_rows["language"].astype(str).tolist()
    predictions = {}
    for display_name, filename in MODEL_FILES.items():
        model_path = model_dir / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Saved classifier not found: {model_path}")
        classifier = joblib.load(model_path)
        predictions[display_name] = classifier.predict(test_features).tolist()
    predictions["Rule-based baseline"] = [
        classify_with_rules(text) for text in test_rows["text"].astype(str)
    ]

    report_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows, matrices = [], {}
    for display_name, model_predictions in predictions.items():
        metrics, matrix = calculate_metrics(y_true, model_predictions)
        matrices[display_name] = matrix
        comparison_rows.append({"approach": display_name, **metrics, "test_rows": len(test_rows)})
        figure_name = FIGURE_NAMES[display_name]
        _write_confusion_matrix_svg(
            matrix,
            MATRIX_LABELS,
            f"{display_name} confusion matrix",
            report_dir / f"confusion_matrix_{figure_name}.svg",
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(report_dir / "model_comparison.csv", index=False, float_format="%.6f")

    pair_ids_overlap = split_check["pair_id_overlap"]
    if pair_ids_overlap:
        pair_note = (
            f"WARNING: {len(pair_ids_overlap)} original pair_id value(s) occur in both splits. "
            "Related passages on both sides can make held-out results optimistic. Rebuild split_group_id "
            "so every row from a source pair shares a group, split by that group, retrain on training "
            "data only, and evaluate again."
        )
    else:
        pair_note = "No original pair_id values cross the train/test boundary; every source pair stayed on one side."

    table_rows = [
        "| Approach | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Abstentions |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison.itertuples(index=False):
        table_rows.append(
            f"| {row.approach} | {row.accuracy:.4f} | {row.precision:.4f} | "
            f"{row.recall:.4f} | {row.f1_score:.4f} | {row.abstentions} |"
        )
    table = "\n".join(table_rows)
    report_lines = [
        "# Held-out model evaluation",
        "",
        "## Data used",
        "",
        f"- Held-out rows evaluated: {len(test_rows):,}",
        f"- English rows: {int((test_rows.language == 'english').sum()):,}",
        f"- Urdu rows: {int((test_rows.language == 'urdu').sum()):,}",
        f"- Saved training rows: {metadata['train_rows']:,} (not passed to prediction)",
        f"- Train/test group overlap: {bool(split_check['train_group_overlap'])}",
        f"- Vectorizer fitting record: {metadata['vectorizer_fit_on']}",
        f"- Original pair IDs crossing the boundary: {len(pair_ids_overlap)}",
        f"- {pair_note}",
        "",
        "Evaluation loaded the saved vectorizer and classifiers and used transform/predict on held-out rows. It did not fit or retrain any artifact.",
        "",
        "## Metrics",
        "",
        table,
        "",
        "Precision, recall, and F1 are macro averages across English and Urdu. Accuracy is the fraction of all predictions that match the true label. The rule baseline can return mixed or insufficient; evaluation counts those as abstentions, incorrect for accuracy and missed for recall. Confusion matrices include an abstain column.",
        "",
        "- **Accuracy:** correct predictions divided by all test examples.",
        "- **Precision:** among predictions of a language, how many truly have that language.",
        "- **Recall:** among examples of a language, how many were found.",
        "- **F1-score:** a combined score that balances precision and recall.",
        "- **Confusion matrix:** counts correct and mistaken predictions; rows are true labels and columns are predicted labels.",
        "",
        "## Confusion matrices",
        "",
        "The shaded cell contains the number of examples. Diagonal cells are correct predictions.",
        "",
    ]
    for display_name in predictions:
        figure_name = FIGURE_NAMES[display_name]
        report_lines.extend(
            [
                f"### {display_name}",
                "",
                f"![{display_name} confusion matrix](confusion_matrix_{figure_name}.svg)",
                "",
            ]
        )
    report_lines.extend(
        [
            "## Interpretation limits",
            "",
            "These scores describe this held-out portion of CLEU, a text-reuse corpus. They do not establish performance on casual conversation, social media, other domains, or Roman Urdu. The rule-based baseline uses script cues and is not machine learning.",
            "",
        ]
    )
    (report_dir / "evaluation_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "comparison": comparison,
        "matrices": matrices,
        "test_rows": len(test_rows),
        "train_test_pair_id_overlap": pair_ids_overlap,
        "report_dir": report_dir,
    }


def main() -> None:
    """Run evaluation using the clean CSV and saved model artifacts."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Clean dataset not found: {DATA_PATH}")
    result = evaluate_models(pd.read_csv(DATA_PATH, encoding="utf-8"))
    print(result["comparison"].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved report and confusion matrices in {result['report_dir']}")
    if result["train_test_pair_id_overlap"]:
        print(f"WARNING: original pair IDs cross the split: {result['train_test_pair_id_overlap']}")
    else:
        print("Verified: no original pair IDs cross the train/test boundary.")


if __name__ == "__main__":
    main()
