"""Lightly clean sentiment CSV files (URLs, mentions, HTML entities).

Reads ``datasets/raw/sentiment_{train,test}.csv`` and writes the cleaned copies
to ``datasets/processed/``. Example: a raw row with ``"@user check https://x
&amp; help"`` becomes ``"check & help"``.
"""

import pandas as pd
from pathlib import Path
from app.ai.preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "datasets" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "datasets" / "processed"

def preprocess_sentiment_text(text: str) -> str:
    """Clean one sentiment sample without lowercasing or dropping punctuation.

    Example: ``"@user I don't like this! https://x"`` -> ``"I don't like
    this! "`` (whitespace normalized by ``clean_text``).
    """
    return clean_text(
        text,
        lowercase=False,
        remove_urls_flag=True,
        remove_mentions_flag=True,
        remove_html_flag=True,
        remove_punctuation_flag=False,
        normalize_whitespace_flag=True,
    )

def process_dataset(input_path: Path, output_path: Path):
    """Clean every row's ``text`` column and write a CSV copy to ``output_path``.

    Example: ``datasets/raw/sentiment_test.csv`` (3,432 rows) ->
    ``datasets/processed/sentiment_test.csv`` (3,432 rows, cleaned text).
    """
    df = pd.read_csv(input_path)

    df["text"] = df["text"].apply(preprocess_sentiment_text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(df)}")

def main():
    """Clean both sentiment splits from ``datasets/raw`` into ``datasets/processed``.

    Example output: ``Saved: .../sentiment_train.csv`` / ``Rows: ...``.
    """
    process_dataset(
        RAW_DATA_DIR / "sentiment_train.csv",
        PROCESSED_DATA_DIR / "sentiment_train.csv",
    )

    process_dataset(
        RAW_DATA_DIR / "sentiment_test.csv",
        PROCESSED_DATA_DIR / "sentiment_test.csv",
    )

if __name__ == "__main__":
    main()
