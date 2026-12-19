"""Download the Tweet Sentiment Extraction dataset into ``datasets/raw/``.

Requires the ``notebooks`` group (``datasets``, ``pandas``). Writes
``sentiment_train.csv`` and ``sentiment_test.csv``; needs network access.
"""

from pathlib import Path

from datasets import load_dataset

# Download dataset from Hugging Face

dataset = load_dataset("mteb/tweet_sentiment_extraction")

# Create output directory
output_dir = Path("datasets/raw")
output_dir.mkdir(parents=True, exist_ok=True)

# Save train and test splits
dataset["train"].to_pandas().to_csv(
    output_dir / "sentiment_train.csv",
    index=False,
)

dataset["test"].to_pandas().to_csv(
    output_dir / "sentiment_test.csv",
    index=False,
)

print("Sentiment dataset saved successfully!")