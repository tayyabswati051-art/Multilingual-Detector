"""Create the labeled CSV from the downloaded official CLEU archive."""

from pathlib import Path

from src.data import load_cleu_zip


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_PATH = PROJECT_ROOT / "data" / "raw" / "CLEU.zip"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cleu_labeled.csv"


def main() -> None:
    """Validate the archive, write clean rows, and show a small summary."""
    if not ARCHIVE_PATH.exists():
        raise FileNotFoundError(
            f"CLEU archive not found at {ARCHIVE_PATH}. "
            "Place the official CLEU.zip file in data/raw/."
        )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = load_cleu_zip(ARCHIVE_PATH)
    records.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    print(f"Saved {len(records):,} validated records to {OUTPUT_PATH}")
    print("Counts by language:")
    print(records["language"].value_counts().sort_index().to_string())
    print("Counts by source category:")
    print(records["category"].value_counts().sort_index().to_string())
    print(f"Unique original pair IDs: {records['pair_id'].nunique():,}")
    print(f"Leakage-safe split groups: {records['split_group_id'].nunique():,}")


if __name__ == "__main__":
    main()
