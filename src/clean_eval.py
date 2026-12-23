"""Build, train, and evaluate an isolated leakage-safe Roman Urdu dataset copy.

The existing Roman Urdu v1 files are read-only inputs. All outputs go into
separate ``*_clean_eval`` directories, which must not already exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression

from src.roman_urdu_evaluate import _svg_confusion, calculate_metrics
from src.roman_urdu_preprocessing import normalize_text
from src.roman_urdu_train import LABEL_ORDER, build_vectorizer


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA = ROOT / "data" / "processed" / "roman_urdu_v1" / "labeled.csv"
DATA_DIR = ROOT / "data" / "processed" / "roman_urdu_v1_clean_eval"
MODEL_DIR = ROOT / "models" / "roman_urdu_v1_clean_eval"
REPORT_DIR = ROOT / "reports" / "roman_urdu_v1_clean_eval"
RANDOM_STATE = 42
TEST_SIZE = 0.20


class _UnionFind:
    """Small helper for retaining connected source and text groups."""

    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def prepare_clean_records(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add model keys/groups and exclude ambiguous or empty-key components.

    Conflicting keys are counted over the entire input. If a conflict or an
    empty-normalized row belongs to a component, the entire connected component
    is excluded. Empty keys are never linked to one another by their key.
    """
    required = {"text", "language", "source", "source_record_id", "pair_id", "split_group_id"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if records.empty:
        raise ValueError("The source dataset is empty")
    if "row_id" in records and records["row_id"].duplicated().any():
        raise ValueError("row_id values must be unique")

    result = records.copy().reset_index(drop=True)
    if "row_id" not in result:
        result["row_id"] = result.index.astype(str)
    else:
        result["row_id"] = result["row_id"].astype(str)
    if not set(result["language"].dropna().astype(str)).issubset(set(LABEL_ORDER)):
        raise ValueError("Dataset contains a language label outside the four expected classes")

    keys: list[str] = []
    for value in result["text"]:
        if not isinstance(value, str):
            keys.append("")
        else:
            keys.append(normalize_text(value))
    result["model_normalized_text"] = keys

    union_find = _UnionFind(len(result))
    split_owner: dict[str, int] = {}
    pair_owner: dict[str, int] = {}
    text_owner: dict[str, int] = {}
    for position, row in enumerate(result.itertuples(index=False)):
        split_group = getattr(row, "split_group_id")
        if pd.notna(split_group) and str(split_group).strip():
            group_key = str(split_group)
            if group_key in split_owner:
                union_find.union(position, split_owner[group_key])
            else:
                split_owner[group_key] = position

        pair_id = getattr(row, "pair_id")
        if pd.notna(pair_id) and str(pair_id).strip():
            pair_key = str(pair_id)
            if pair_key in pair_owner:
                union_find.union(position, pair_owner[pair_key])
            else:
                pair_owner[pair_key] = position

        key = keys[position]
        if key:
            if key in text_owner:
                union_find.union(position, text_owner[key])
            else:
                text_owner[key] = position

    component_rows: dict[int, list[int]] = {}
    for position in range(len(result)):
        component_rows.setdefault(union_find.find(position), []).append(position)

    key_labels: dict[str, set[str]] = {}
    for key, label in zip(keys, result["language"].astype(str)):
        if key:
            key_labels.setdefault(key, set()).add(label)
    conflicting_keys = {key for key, labels in key_labels.items() if len(labels) > 1}

    component_info = {}
    for root, positions in component_rows.items():
        has_conflict = any(keys[pos] in conflicting_keys for pos in positions)
        has_empty = any(not keys[pos] for pos in positions)
        reasons = []
        if has_conflict:
            reasons.append("conflicting_normalized_text")
        if has_empty:
            reasons.append("empty_normalized_text")
        component_info[root] = (positions, reasons)

    group_ids = [""] * len(result)
    excluded_positions: set[int] = set()
    excluded_records = []
    conflict_components = empty_components = 0
    conflict_excluded = empty_excluded = 0
    both_reason_components = both_reason_records = 0
    for root, (positions, reasons) in component_info.items():
        stable_id = f"clean_group_{min(positions):06d}"
        for position in positions:
            group_ids[position] = stable_id
        if reasons:
            excluded_positions.update(positions)
            conflict_components += "conflicting_normalized_text" in reasons
            empty_components += "empty_normalized_text" in reasons
            conflict_excluded += len(positions) if "conflicting_normalized_text" in reasons else 0
            empty_excluded += len(positions) if "empty_normalized_text" in reasons else 0
            if "conflicting_normalized_text" in reasons and "empty_normalized_text" in reasons:
                both_reason_components += 1
                both_reason_records += len(positions)
            for position in positions:
                row = result.iloc[position]
                excluded_records.append({
                    "row_id": row["row_id"],
                    "text": row["text"],
                    "language": row["language"],
                    "source": row["source"],
                    "source_record_id": row["source_record_id"],
                    "pair_id": row["pair_id"],
                    "split_group_id": row["split_group_id"],
                    "clean_eval_group_id": stable_id,
                    "model_normalized_text": row["model_normalized_text"],
                    "exclusion_reason": ";".join(reasons),
                })

    result["clean_eval_group_id"] = group_ids
    excluded = pd.DataFrame(excluded_records)
    clean = result.drop(index=sorted(excluded_positions)).reset_index(drop=True)
    audit = {
        "input_rows": int(len(result)),
        "nonempty_normalized_key_count": int(len(key_labels)),
        "conflicting_normalized_text_key_count_full_dataset": int(len(conflicting_keys)),
        "connected_components_with_conflicting_keys": int(conflict_components),
        "records_excluded_due_to_conflicting_components": int(conflict_excluded),
        "empty_normalized_text_row_count": int(sum(not key for key in keys)),
        "connected_components_with_empty_normalized_rows": int(empty_components),
        "records_excluded_due_to_empty_normalized_components": int(empty_excluded),
        "records_excluded_total": int(len(excluded_positions)),
        "connected_components_excluded_for_both_reasons": int(both_reason_components),
        "records_excluded_for_both_reasons": int(both_reason_records),
        "retained_rows": int(len(clean)),
        "retained_class_counts": clean["language"].value_counts().sort_index().to_dict(),
        "retained_source_counts": clean["source"].value_counts().sort_index().to_dict(),
        "grouping": ["existing split_group_id", "nonempty CLEU pair_id", "nonempty normalize_text key"],
        "empty_normalized_keys_are_not_grouped_together": True,
        "labels_are_not_guessed_or_changed": True,
    }
    return clean, excluded, audit


def make_group_split(records: pd.DataFrame, test_size: float = TEST_SIZE,
                     random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray, dict]:
    """Choose a deterministic group split with all classes in both partitions."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    groups = records["clean_eval_group_id"].astype(str).to_numpy()
    labels = records["language"].astype(str).to_numpy()
    if set(labels) != set(LABEL_ORDER):
        raise ValueError("All four classes must be present before splitting")
    splitter = GroupShuffleSplit(n_splits=256, test_size=test_size, random_state=random_state)
    full_distribution = records["language"].value_counts(normalize=True)
    best = None
    best_score = float("inf")
    for train_idx, test_idx in splitter.split(records, labels, groups):
        if set(labels[train_idx]) != set(LABEL_ORDER) or set(labels[test_idx]) != set(LABEL_ORDER):
            continue
        test_distribution = pd.Series(labels[test_idx]).value_counts(normalize=True)
        score = sum(abs(float(test_distribution.get(label, 0)) - float(full_distribution.get(label, 0)))
                    for label in LABEL_ORDER)
        if score < best_score:
            best, best_score = (train_idx, test_idx), score
    if best is None:
        raise ValueError("Could not make a grouped split with all four classes on both sides")

    train_idx, test_idx = best
    train = records.iloc[train_idx]
    test = records.iloc[test_idx]
    if set(train.clean_eval_group_id) & set(test.clean_eval_group_id):
        raise RuntimeError("Connected group leakage detected")
    if set(train.model_normalized_text) & set(test.model_normalized_text):
        raise RuntimeError("Model-normalized text leakage detected")
    train_pairs = set(train.pair_id.dropna().astype(str)) - {""}
    test_pairs = set(test.pair_id.dropna().astype(str)) - {""}
    if train_pairs & test_pairs:
        raise RuntimeError("CLEU pair leakage detected")

    info = {
        "random_state": random_state,
        "test_fraction_target": test_size,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_group_count": int(train.clean_eval_group_id.nunique()),
        "test_group_count": int(test.clean_eval_group_id.nunique()),
        "train_class_counts": train.language.value_counts().sort_index().to_dict(),
        "test_class_counts": test.language.value_counts().sort_index().to_dict(),
        "group_overlap_count": 0,
        "model_normalized_key_overlap_count": 0,
        "cleu_pair_overlap_count": 0,
        "class_distribution_l1_deviation": float(best_score),
    }
    return train_idx, test_idx, info


def train_and_evaluate(records: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray,
                       model_dir: str | Path, report_dir: str | Path, *,
                       overwrite_existing: bool = False) -> dict:
    """Fit Logistic Regression on training rows and evaluate held-out rows.

    Overwriting is allowed only for the existing clean-evaluation artifacts;
    the caller must first verify its saved dataset and split manifest.
    """
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    if overwrite_existing:
        if not model_dir.is_dir() or not report_dir.is_dir():
            raise FileNotFoundError("Clean-evaluation model and report folders must already exist")
    else:
        model_dir.mkdir(parents=True, exist_ok=False)
        report_dir.mkdir(parents=True, exist_ok=False)
    train = records.iloc[train_idx]
    test = records.iloc[test_idx]

    vectorizer = build_vectorizer(language_aware=True)
    train_features = vectorizer.fit_transform(train.text.astype(str))
    test_features = vectorizer.transform(test.text.astype(str))
    y_train = train.language.astype(str)
    y_test = test.language.astype(str).to_numpy()
    model = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(train_features, y_train)

    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    joblib.dump(model, model_dir / "logistic_regression.joblib")

    predicted = model.predict(test_features).astype(str).tolist()
    evaluation = {"test_rows": int(len(test)), "training_rows_not_evaluated": int(len(train))}
    metrics = calculate_metrics(y_test, predicted)
    evaluation["logistic_regression"] = metrics
    _svg_confusion(metrics["confusion_matrix"], "Logistic Regression",
                   report_dir / "logistic_regression_confusion_matrix.svg")
    (report_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


def retrain_existing_clean_evaluation() -> dict:
    """Retrain only saved clean-evaluation models using its frozen split.

    This function does not write to the dataset, audit, excluded-row file, or
    split manifest. Only the clean-evaluation models, metadata, and reports are
    refreshed; original and Roman Urdu v1 artifacts are not touched.
    """
    dataset_path = DATA_DIR / "clean_labeled.csv"
    manifest_path = MODEL_DIR / "split_manifest.csv"
    metadata_path = MODEL_DIR / "training_metadata.json"
    required_paths = (dataset_path, manifest_path, metadata_path, MODEL_DIR, REPORT_DIR)
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Existing clean-evaluation files are missing: " + ", ".join(missing))

    records = pd.read_csv(dataset_path, dtype={
        "row_id": "string", "text": "string", "pair_id": "string",
        "clean_eval_group_id": "string",
    })
    manifest = pd.read_csv(manifest_path, dtype={"row_id": "string"})
    if len(records) != len(manifest) or records["row_id"].astype(str).tolist() != manifest["row_id"].astype(str).tolist():
        raise ValueError("Saved manifest does not match the clean-evaluation dataset")
    expected_keys = records["text"].astype(str).map(normalize_text).tolist()
    if expected_keys != manifest["model_normalized_text"].astype(str).tolist():
        raise ValueError("Saved normalized-text keys do not match the dataset")
    if records["clean_eval_group_id"].astype(str).tolist() != manifest["clean_eval_group_id"].astype(str).tolist():
        raise ValueError("Saved connected-group IDs do not match the dataset")
    if set(records["language"].astype(str)) != set(LABEL_ORDER):
        raise ValueError("Clean-evaluation dataset must contain all four classes")
    if set(manifest["split"].astype(str)) != {"train", "test"}:
        raise ValueError("Saved split manifest must contain only train and test rows")

    train_idx = manifest.index[manifest["split"].eq("train")].to_numpy()
    test_idx = manifest.index[manifest["split"].eq("test")].to_numpy()
    if not len(train_idx) or not len(test_idx):
        raise ValueError("Saved clean-evaluation split must contain training and test rows")
    train_groups = set(manifest.iloc[train_idx]["clean_eval_group_id"].astype(str))
    test_groups = set(manifest.iloc[test_idx]["clean_eval_group_id"].astype(str))
    train_keys = set(manifest.iloc[train_idx]["model_normalized_text"].astype(str))
    test_keys = set(manifest.iloc[test_idx]["model_normalized_text"].astype(str))
    if train_groups & test_groups or train_keys & test_keys:
        raise ValueError("Saved clean-evaluation manifest contains train/test leakage")
    pair_column = records["pair_id"].astype("string").fillna("").astype(str)
    train_pairs = set(pair_column.iloc[train_idx]) - {""}
    test_pairs = set(pair_column.iloc[test_idx]) - {""}
    if train_pairs & test_pairs:
        raise ValueError("Saved manifest splits a CLEU pair")

    evaluation = train_and_evaluate(
        records, train_idx, test_idx, MODEL_DIR, REPORT_DIR, overwrite_existing=True
    )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["preprocessing"] = {
        "word_features": "English stopwords, actual NLTK WordNet English lemmatization, then English stemming; Roman Urdu tokens preserved",
        "character_features": "Full NFKC-normalized text retained for spelling patterns",
        "same_vectorizer_for_training_and_prediction": True,
    }
    metadata["evaluation_test_rows"] = int(len(test_idx))
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"evaluation": evaluation, "train_rows": len(train_idx),
            "test_rows": len(test_idx)}


def run_clean_evaluation() -> dict:
    """Create all clean-evaluation outputs, refusing to overwrite any path."""
    output_dirs = (DATA_DIR, MODEL_DIR, REPORT_DIR)
    existing = [str(path) for path in output_dirs if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing output directories: " + ", ".join(existing))
    if not SOURCE_DATA.is_file():
        raise FileNotFoundError(f"V1 processed dataset not found: {SOURCE_DATA}")

    source = pd.read_csv(SOURCE_DATA, dtype={"text": "string", "row_id": "string"})
    clean, excluded, audit = prepare_clean_records(source)
    train_idx, test_idx, split_info = make_group_split(clean)
    DATA_DIR.mkdir(parents=True, exist_ok=False)
    clean.to_csv(DATA_DIR / "clean_labeled.csv", index=False, encoding="utf-8")
    excluded.to_csv(DATA_DIR / "excluded_records.csv", index=False, encoding="utf-8")

    manifest = clean[["row_id", "clean_eval_group_id", "model_normalized_text"]].copy()
    manifest["split"] = "train"
    manifest.loc[test_idx, "split"] = "test"
    # Keep the manifest in the model output folder beside the split metadata.
    evaluation = train_and_evaluate(clean, train_idx, test_idx, MODEL_DIR, REPORT_DIR)
    manifest.to_csv(MODEL_DIR / "split_manifest.csv", index=False, encoding="utf-8")

    metadata = {
        "dataset_path": "data/processed/roman_urdu_v1_clean_eval/clean_labeled.csv",
        "source_dataset_path": "data/processed/roman_urdu_v1/labeled.csv",
        "labels": LABEL_ORDER,
        "vectorizer_fit_on_training_rows_only": True,
        "grouping_key_function": "src.roman_urdu_preprocessing.normalize_text",
        "split": split_info,
    }
    (MODEL_DIR / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    audit["split"] = split_info
    audit["evaluation_test_rows"] = evaluation["test_rows"]
    audit["models"] = ["LogisticRegression"]
    (DATA_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return {"audit": audit, "evaluation": evaluation}


if __name__ == "__main__":
    result = retrain_existing_clean_evaluation()
    print("Training rows:", result["train_rows"])
    print("Held-out test rows:", result["test_rows"])
    print(json.dumps(result["evaluation"], indent=2))
