import pandas as pd
from pathlib import Path
from app.ai.preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "datasets" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "datasets" / "processed"

def preprocess_sentiment_text(text: str) -> str:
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
    df = pd.read_csv(input_path)

    df["text"] = df["text"].apply(preprocess_sentiment_text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {len(df)}")

def main():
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
