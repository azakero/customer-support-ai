from pathlib import Path

from datasets import load_dataset

# Download dataset from Hugging Face

dataset = load_dataset("mteb/banking77")

# Create output directory
output_dir = Path("datasets/raw")
output_dir.mkdir(parents=True, exist_ok=True)

# Save train and test splits
dataset["train"].to_pandas().to_csv(
    output_dir / "banking77_train.csv",
    index=False,
)

dataset["test"].to_pandas().to_csv(
    output_dir / "banking77_test.csv",
    index=False,
)

print("BANKING77 dataset saved successfully!")