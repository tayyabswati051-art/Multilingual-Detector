"""Source-aware curation for the four-class multilingual dataset.

UCI's sentiment column is deliberately ignored. Roman Urdu labels from UCI
are weakly curated using the transparent marker rules below; ambiguous rows
are rejected rather than guessed.
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd


LABELS = {"english", "urdu_script", "roman_urdu", "mixed"}
ROMAN_MARKERS = set("aap apki apke apko main mein mujhe mujhy hai hain ha ho hun tha thi nahi nhi kya kia ka ki ke ko se pe par aur bhi ye yeh wo woh tum tera meri mera hum un kar kro raha rahi rha rhe kyun kyu jab tak ab kal aaj bhai acha achi bohat bahut zyada koi kuch allah apna apni tu uski unki itna itni gaya gye gaye ga gi".split())
ENGLISH_CUES = set("hello hi please thank thanks sorry welcome everyone because but why what how do can will would should the and this that you your they we i good great awesome love nice very today python learn".split())
_URDU_SCRIPT = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_key(text: str) -> str:
    """Normalize a text only for duplicate and group detection."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN.findall(text)}


def label_uci_text(text: object) -> str | None:
    """Return a conservative UCI language label, or None when ambiguous."""
    if not isinstance(text, str) or not text.strip():
        return None
    urdu_script = bool(_URDU_SCRIPT.search(text))
    latin = bool(re.search(r"[A-Za-z]", text))
    if urdu_script:
        return "mixed" if latin else "urdu_script"
    tokens = _tokens(text)
    roman_hits = tokens & ROMAN_MARKERS
    english_hits = tokens & ENGLISH_CUES
    if len(roman_hits) >= 2:
        # A greeting or clear English switch phrase makes it code-switched.
        greeting = bool(tokens & {"hello", "hi", "please", "thanks", "thank", "sorry"})
        if greeting or len(english_hits) >= 2:
            return "mixed"
        return "roman_urdu"
    if not roman_hits and len(english_hits) >= 3:
        return "english"
    return None


def read_uci_zip(path: str | Path) -> pd.DataFrame:
    """Read the observed headerless UCI CSV, retaining source row IDs."""
    with zipfile.ZipFile(path) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected one CSV in UCI archive; found {len(csv_names)}")
        with archive.open(csv_names[0]) as handle:
            frame = pd.read_csv(handle, header=None, dtype="string", encoding="utf-8", on_bad_lines="skip")
    if frame.shape[1] < 2:
        raise ValueError("UCI CSV must contain text and sentiment fields")
    # Deliberately do not expose/use sentiment or the irregular third field.
    return pd.DataFrame({
        "text": frame.iloc[:, 0],
        "source": "uci_roman_urdu",
        "source_record_id": [f"uci:{i}" for i in range(len(frame))],
        "pair_id": pd.NA,
        "source_group_id": [f"uci:{i}" for i in range(len(frame))],
    })


def prepare_code_switch(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Aggregate word-level codes into one label per sentence."""
    required = {"sentence", "word", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Code-switch CSV missing columns: {sorted(required - set(frame.columns))}")
    stats = {"input_word_rows": len(frame), "missing_word_rows": int(frame["word"].isna().sum())}
    incomplete = set(frame.loc[frame["word"].isna(), "sentence"].dropna().astype(str))
    valid = frame.dropna(subset=["sentence", "word", "label"]).copy()
    valid["sentence"] = valid["sentence"].astype(str).str.strip()
    valid["label"] = valid["label"].astype(str).str.upper().str.strip()
    valid = valid[valid["sentence"].ne("") & ~valid["sentence"].isin(incomplete)
                  & valid["label"].isin({"ENG", "URD", "MIX"})]
    stats["sentences_excluded_for_missing_word"] = len(incomplete)
    rows = []
    for sentence, group in valid.groupby("sentence", sort=False):
        labels = set(group["label"])
        has_eng, has_urd = "ENG" in labels, "URD" in labels
        if has_eng and has_urd:
            target = "mixed"
        elif has_urd:
            target = "roman_urdu"
        elif has_eng:
            target = "english"
        else:
            continue
        rows.append({"text": sentence, "language": target, "source": "codesaviours_code_switch",
                     "source_record_id": f"cs:{normalize_key(sentence)}", "pair_id": pd.NA,
                     "source_group_id": f"cs:{normalize_key(sentence)}"})
    result = pd.DataFrame(rows, columns=["text", "language", "source", "source_record_id", "pair_id", "source_group_id"])
    stats["sentence_count"] = len(result)
    return result, stats


def validate_and_group(records: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate rows; join source pairs and identical text into safe groups."""
    required = {"text", "language", "source", "source_record_id", "pair_id", "source_group_id"}
    if not required.issubset(records.columns):
        raise ValueError(f"Missing required columns: {sorted(required - set(records.columns))}")
    result = records.copy()
    stats = {"input_rows": len(result)}
    valid = result["text"].map(lambda v: isinstance(v, str) and bool(v.strip()))
    valid &= result["language"].isin(LABELS)
    stats["invalid_rows"] = int((~valid).sum())
    result = result.loc[valid].copy()
    result["text"] = result["text"].map(lambda s: " ".join(unicodedata.normalize("NFKC", s).split()))
    result["_key"] = result["text"].map(normalize_key)
    # Conflicting text labels are unsafe: remove every conflicting version.
    conflicts = set(result.groupby("_key")["language"].nunique().loc[lambda n: n > 1].index)
    stats["conflicting_text_keys"] = len(conflicts)
    result = result[~result["_key"].isin(conflicts)].copy()
    result = result.drop_duplicates(subset=["source", "source_record_id", "language", "_key"])

    # Union source groups, CLEU pair IDs, and normalized exact-text duplicates.
    parent = {str(g): str(g) for g in result["source_group_id"].dropna().unique()}
    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb)); parent[hi] = lo
    pair_owner: dict[str, str] = {}
    text_owner: dict[str, str] = {}
    for _, row in result.iterrows():
        group = str(row["source_group_id"])
        if pd.notna(row["pair_id"]):
            pair = str(row["pair_id"])
            if pair in pair_owner: union(group, pair_owner[pair])
            else: pair_owner[pair] = group
        key = row["_key"]
        if isinstance(key, str):
            if key in text_owner: union(group, text_owner[key])
            else: text_owner[key] = group
    result["split_group_id"] = result["source_group_id"].map(lambda g: find(str(g)))
    result = result.drop(columns="_key").reset_index(drop=True)
    stats["retained_rows"] = len(result)
    stats["split_groups"] = result["split_group_id"].nunique()
    return result, stats
