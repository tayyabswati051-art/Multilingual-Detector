"""Read the official CLEU XML archive and validate its labeled passages."""

from __future__ import annotations

import re
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


EXPECTED_XML_NAME = "corpus-final.xml"
CATEGORY_LABELS = {
    "P": "paraphrased_copy",
    "V": "near_copy",
    "I": "independently_written",
}
_ID_PATTERN = re.compile(r"^(?P<article>\d+)(?P<urdu>P?)(?P<segment>-.+)$")
_URDU_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")


def validate_records(records: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and remove blank or repeated labeled texts.

    Exact repeated source records (same record ID) are removed. Identical
    passage text under different source IDs is retained because those IDs may
    have distinct pair/category context; the later split must group connected
    duplicates to prevent the same text appearing in train and test.
    """
    required = {"pair_id", "record_id", "language", "category", "text"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    result = records.copy()
    for column in required:
        result[column] = result[column].astype("string").str.strip()
    result = result.dropna(subset=list(required))
    result = result[result["text"].ne("")]
    result = result[result["language"].isin(["english", "urdu"])]
    result = result[result["category"].isin(CATEGORY_LABELS.values())]
    result = result.drop_duplicates(subset=["record_id"], keep="first")
    result = result.reset_index(drop=True)
    if result.empty:
        raise ValueError("No valid records remain after validation")
    return result


def assign_split_groups(records: pd.DataFrame) -> pd.DataFrame:
    """Keep pairs and repeated same-language passages in one future split.

    The original ``pair_id`` is retained. ``split_group_id`` is a connected
    group: records from a pair stay together, and pairs sharing identical
    normalized same-language text are linked to prevent exact-text leakage.
    """
    result = records.copy()
    parents = {pair_id: pair_id for pair_id in result["pair_id"].unique()}

    def find(value: str) -> str:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            # Stable root selection makes the generated IDs reproducible.
            low, high = sorted((left_root, right_root))
            parents[high] = low

    text_owner: dict[tuple[str, str], str] = {}
    for row in result.itertuples(index=False):
        normalized = unicodedata.normalize("NFKC", row.text).strip()
        if row.language == "english":
            normalized = normalized.casefold()
        key = (row.language, normalized)
        if key in text_owner:
            union(row.pair_id, text_owner[key])
        else:
            text_owner[key] = row.pair_id

    result["split_group_id"] = result["pair_id"].map(find)
    return result


def load_cleu_zip(zip_path: str | Path) -> pd.DataFrame:
    """Parse the observed CLEU XML inside its ZIP and return labeled rows.

    CLEU IDs use a trailing ``P`` after the article number for the Urdu
    passage; the matching English ID omits that marker. The XML category
    codes are P, V, and I. The returned pair_id removes only the language
    marker, retaining the remaining source ID to group related records.
    """
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        if EXPECTED_XML_NAME not in archive.namelist():
            raise ValueError(f"Archive must contain {EXPECTED_XML_NAME}")
        root = ET.fromstring(archive.read(EXPECTED_XML_NAME))

    rows = []
    for element in root:
        if element.tag not in {"r", "v"}:
            continue
        record_id = (element.get("id") or "").strip()
        match = _ID_PATTERN.fullmatch(record_id)
        if not match:
            continue
        language = "urdu" if match.group("urdu") == "P" else "english"
        category_code = element.get("classification")
        category = CATEGORY_LABELS.get(category_code)
        text = " ".join((element.text or "").split())
        if category is None or not text:
            continue
        if language == "urdu" and not _URDU_SCRIPT.search(text):
            continue
        pair_id = f"{match.group('article')}{match.group('segment')}"
        rows.append(
            {
                "pair_id": pair_id,
                "record_id": record_id,
                "language": language,
                "category": category,
                "text": text,
            }
        )
    if not rows:
        raise ValueError("No valid CLEU passages found in the XML archive")
    valid = validate_records(pd.DataFrame(rows))
    return assign_split_groups(valid)
