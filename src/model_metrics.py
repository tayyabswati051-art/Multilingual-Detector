"""Evaluation metrics and confusion-matrix rendering for the multilingual model."""

from __future__ import annotations

from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.model_features import LABEL_ORDER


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
