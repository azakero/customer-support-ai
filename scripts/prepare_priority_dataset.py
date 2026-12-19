import re
import pandas as pd

from pathlib import Path


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA = (
    BASE_DIR
    / "datasets"
    / "raw"
    / "twitter_full.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "datasets"
    / "processed"
)

OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------
# Priority rules
# ---------------------------------------------------------------------

HIGH_PRIORITY_PATTERNS = [
    r"\bstolen\b",
    r"\bstole\b",
    r"\btheft\b",
    r"\bfraud\b",
    r"\bhacked\b",
    r"\bhack\b",
    r"\bunauthori[sz]ed\b",
    r"\bscam\b",
    r"\bscammed\b",
    r"\bsuspicious transaction\b",
    r"\bmissing money\b",
    r"\bmoney stolen\b",
    r"\baccount compromised\b",
    r"\bsecurity\b",
]

MEDIUM_PRIORITY_PATTERNS = [
    r"\bnot working\b",
    r"\bdoesn't work\b",
    r"\bfailed\b",
    r"\bfailure\b",
    r"\bdeclined\b",
    r"\bblocked\b",
    r"\bproblem\b",
    r"\bissue\b",
    r"\brefund\b",
    r"\btransfer\b",
    r"\bpayment\b",
    r"\bwithdraw\b",
    r"\bcard\b",
    r"\bdelivery\b",
]


def contains_pattern(text: str, patterns: list[str]) -> bool:
    """Return True if any regex pattern matches anywhere in ``text``.

    Example: ``contains_pattern("my card was stolen", HIGH_PRIORITY_PATTERNS)``
    -> ``True``.
    """
    return any(
        re.search(pattern, text)
        for pattern in patterns
    )


def assign_priority(text: str) -> str:
    """
    Assign a weakly-supervised priority label.

    High priority takes precedence over medium.
    Everything else is considered low priority.

    Example: ``assign_priority("Someone stole my card")`` -> ``"high"``;
    ``assign_priority("My refund failed")`` -> ``"medium"``;
    ``assign_priority("How do I change my address?")`` -> ``"low"``.
    """

    text = str(text).lower()

    if contains_pattern(text, HIGH_PRIORITY_PATTERNS):
        return "high"

    if contains_pattern(text, MEDIUM_PRIORITY_PATTERNS):
        return "medium"

    return "low"


# ---------------------------------------------------------------------
# Load inbound customer messages
# ---------------------------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(RAW_DATA)

df = df[
    df["inbound"] == True
].copy()

print(f"Inbound messages: {len(df):,}")


# ---------------------------------------------------------------------
# Generate priority labels
# ---------------------------------------------------------------------

print("Generating priority labels...")

df["priority"] = df["text"].apply(assign_priority)


# ---------------------------------------------------------------------
# Inspect distribution
# ---------------------------------------------------------------------

print("\nPriority distribution:")
print(
    df["priority"].value_counts()
)


# ---------------------------------------------------------------------
# Balance dataset
# ---------------------------------------------------------------------

SAMPLES_PER_CLASS = 10_000

balanced_parts = []

for priority in ["low", "medium", "high"]:
    class_df = df[
        df["priority"] == priority
    ]

    sample_size = min(
        len(class_df),
        SAMPLES_PER_CLASS,
    )

    sampled = class_df.sample(
        n=sample_size,
        random_state=42,
    )

    balanced_parts.append(sampled)


balanced_df = pd.concat(
    balanced_parts,
    ignore_index=True,
)


# ---------------------------------------------------------------------
# Keep required columns
# ---------------------------------------------------------------------

balanced_df = balanced_df[
    [
        "tweet_id",
        "text",
        "priority",
    ]
].reset_index(drop=True)


# Shuffle
balanced_df = balanced_df.sample(
    frac=1,
    random_state=42,
).reset_index(drop=True)


# ---------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------

train_size = int(
    len(balanced_df) * 0.8
)

train_df = balanced_df.iloc[
    :train_size
]

test_df = balanced_df.iloc[
    train_size:
]


# ---------------------------------------------------------------------
# Save datasets
# ---------------------------------------------------------------------

train_path = (
    OUTPUT_DIR
    / "priority_train.csv"
)

test_path = (
    OUTPUT_DIR
    / "priority_test.csv"
)

train_df.to_csv(
    train_path,
    index=False,
)

test_df.to_csv(
    test_path,
    index=False,
)


print("\nDataset created successfully.")

print(
    f"Train: {len(train_df):,}"
)

print(
    f"Test:  {len(test_df):,}"
)

print("\nTrain distribution:")
print(
    train_df["priority"].value_counts()
)

print("\nTest distribution:")
print(
    test_df["priority"].value_counts()
)