"""Build the separate four-label Roman Urdu v1 dataset and source audit."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.roman_urdu_data import label_uci_text, prepare_code_switch, read_uci_zip, validate_and_group


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "roman_urdu_v1"
OUTPUT_DIR = ROOT / "data" / "processed" / "roman_urdu_v1"


def build_dataset() -> tuple[pd.DataFrame, dict]:
    cleu_path = ROOT / "data" / "processed" / "cleu_labeled.csv"
    if not cleu_path.exists():
        raise FileNotFoundError(f"Existing CLEU file not found: {cleu_path}")
    cleu = pd.read_csv(cleu_path, dtype={"pair_id": "string", "text": "string"})
    cleu = cleu.rename(columns={"language": "_source_language"})
    cleu["language"] = cleu["_source_language"].map({"english": "english", "urdu": "urdu_script"})
    cleu["source"] = "cleu"
    cleu["source_record_id"] = "cleu:" + cleu["record_id"].astype(str)
    cleu["source_group_id"] = "cleu_pair:" + cleu["pair_id"].astype(str)
    cleu_rows = cleu[["text", "language", "source", "source_record_id", "pair_id", "source_group_id"]]

    uci = read_uci_zip(RAW / "uci_roman_urdu.zip")
    uci["language"] = uci["text"].map(label_uci_text)
    uci_stats = {"input_rows": len(uci), "labeled_rows": int(uci["language"].notna().sum()),
                 "excluded_ambiguous_or_invalid": int(uci["language"].isna().sum())}
    uci = uci.dropna(subset=["language"])

    cs_frame = pd.read_csv(RAW / "code_switching_dataset_labels.csv", dtype="string")
    cs, cs_stats = prepare_code_switch(cs_frame)
    combined = pd.concat([cleu_rows, uci, cs], ignore_index=True)
    combined, validation_stats = validate_and_group(combined)
    audit = {
        "sources": {
            "cleu": {"input_rows": len(cleu_rows), "language_counts": cleu_rows["language"].value_counts().to_dict()},
            "uci_roman_urdu": {**uci_stats},
            "codesaviours_code_switch": cs_stats,
        },
        "validation": validation_stats,
        "final_rows": len(combined),
        "final_language_counts": combined["language"].value_counts().sort_index().to_dict(),
        "source_language_counts": combined.groupby(["source", "language"]).size().unstack(fill_value=0).to_dict(),
        "split_groups": int(combined["split_group_id"].nunique()),
        "original_cleu_pairs": int(combined.loc[combined["source"].eq("cleu"), "pair_id"].nunique()),
        "label_policy": "See data/roman_urdu_v1/SOURCES.md; UCI sentiment ignored; ambiguous UCI rows excluded.",
    }
    return combined, audit


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, audit = build_dataset()
    data.to_csv(OUTPUT_DIR / "labeled.csv", index=False, encoding="utf-8")
    (OUTPUT_DIR / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(data):,} rows to {OUTPUT_DIR / 'labeled.csv'}")
    print(data["language"].value_counts().sort_index().to_string())
    print(f"Source audit: {OUTPUT_DIR / 'data_audit.json'}")


if __name__ == "__main__":
    main()
