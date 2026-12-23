"""Evaluate saved Roman Urdu v1 models on the recorded held-out rows only."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.roman_urdu_train import LABEL_ORDER, MODEL_DIR, ROOT
from src.four_class_baseline import classify_four_class_rule


REPORT_DIR = ROOT / "reports" / "roman_urdu_v1"
DATA_PATH = ROOT / "data" / "processed" / "roman_urdu_v1" / "labeled.csv"


def calculate_metrics(y_true, y_pred) -> dict:
    """Return class-aware metrics and a fixed-order confusion matrix."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, zero_division=0
    )
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision.mean()), "recall_macro": float(recall.mean()),
            "f1_macro": float(f1.mean()),
            "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(f1[i]), "support": int(support[i])}
                          for i, label in enumerate(LABEL_ORDER)},
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABEL_ORDER).tolist()}


def _svg_confusion(matrix: list[list[int]], title: str, path: Path) -> None:
    """Write a dependency-free SVG heatmap of the confusion matrix."""
    cell, left, top = 110, 145, 90
    max_value = max((max(row) for row in matrix), default=1) or 1
    width, height = left + 4 * cell + 25, top + 4 * cell + 35
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
              '<rect width="100%" height="100%" fill="white"/>',
              f'<text x="{left}" y="32" font-family="Arial" font-size="20" font-weight="bold">{title}</text>',
              f'<text x="{left + 160}" y="{height - 5}" font-family="Arial" font-size="14">Predicted label</text>',
              f'<text x="18" y="{top + 2*cell}" transform="rotate(-90 18 {top + 2*cell})" font-family="Arial" font-size="14">Actual label</text>']
    for r, label in enumerate(LABEL_ORDER):
        pieces.append(f'<text x="{left-8}" y="{top+r*cell+cell/2+5}" text-anchor="end" font-family="Arial" font-size="13">{label}</text>')
        pieces.append(f'<text x="{left+r*cell+cell/2}" y="{top-12}" text-anchor="middle" font-family="Arial" font-size="12">{label}</text>')
        for c, value in enumerate(matrix[r]):
            intensity = int(235 - 150 * value / max_value)
            color = f"#{intensity:02x}{min(255, intensity+15):02x}ff"
            x, y = left + c * cell, top + r * cell
            pieces.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="#ffffff"/>')
            pieces.append(f'<text x="{x+cell/2}" y="{y+cell/2+6}" text-anchor="middle" font-family="Arial" font-size="18">{value}</text>')
    pieces.append("</svg>")
    path.write_text("\n".join(pieces), encoding="utf-8")


def evaluate() -> dict:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(DATA_PATH, dtype={"text": "string"})
    manifest = pd.read_csv(MODEL_DIR / "split_manifest.csv")
    metadata = json.loads((MODEL_DIR / "training_metadata.json").read_text(encoding="utf-8"))
    if len(records) != len(manifest) or not manifest["row_id"].equals(pd.Series(range(len(records)))):
        raise ValueError("Split manifest does not match the curated dataset")
    test_idx = manifest.index[manifest["split"].eq("test")].to_numpy()
    train_idx = manifest.index[manifest["split"].eq("train")].to_numpy()
    train_groups = set(manifest.loc[train_idx, "split_group_id"].astype(str))
    test_groups = set(manifest.loc[test_idx, "split_group_id"].astype(str))
    if train_groups & test_groups:
        raise ValueError("split_group_id crosses the train/test boundary")
    train_pairs = set(manifest.loc[train_idx, "pair_id"].fillna("").astype(str)) - {""}
    test_pairs = set(manifest.loc[test_idx, "pair_id"].fillna("").astype(str)) - {""}
    if train_pairs & test_pairs:
        raise ValueError("original pair_id crosses the train/test boundary")
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    features = vectorizer.transform(records.iloc[test_idx]["text"].astype(str))
    y_true = records.iloc[test_idx]["language"].astype(str).to_numpy()
    results = {}
    table = []
    for key, filename in (("naive_bayes", "naive_bayes.joblib"),
                          ("logistic_regression", "logistic_regression.joblib")):
        model = joblib.load(MODEL_DIR / filename)
        prediction = model.predict(features)
        metrics = calculate_metrics(y_true, prediction)
        results[key] = metrics
        _svg_confusion(metrics["confusion_matrix"], key.replace("_", " ").title(), REPORT_DIR / f"{key}_confusion_matrix.svg")
        table.append({"model": key, "accuracy": metrics["accuracy"], "precision_macro": metrics["precision_macro"],
                      "recall_macro": metrics["recall_macro"], "f1_macro": metrics["f1_macro"]})
    rule_predictions = [classify_four_class_rule(text) for text in records.iloc[test_idx]["text"].astype(str)]
    rule_metrics = calculate_metrics(y_true, rule_predictions)
    results["rule_based"] = rule_metrics
    _svg_confusion(rule_metrics["confusion_matrix"], "Four class rule baseline", REPORT_DIR / "rule_based_confusion_matrix.svg")
    table.append({"model": "rule_based", "accuracy": rule_metrics["accuracy"],
                  "precision_macro": rule_metrics["precision_macro"], "recall_macro": rule_metrics["recall_macro"],
                  "f1_macro": rule_metrics["f1_macro"]})
    results["evaluation_protocol"] = {"test_rows": len(test_idx), "training_rows_excluded": len(train_idx),
        "test_records_are_manifest_rows_only": True, "vectorizer_fitted_on_train_only": metadata["training_only_vectorizer_fit"],
        "split_groups_crossing_boundary": len(train_groups & test_groups),
        "original_cleu_pairs_crossing_boundary": len(train_pairs & test_pairs), "label_order": LABEL_ORDER}
    (REPORT_DIR / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(table).to_csv(REPORT_DIR / "comparison.csv", index=False)
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
