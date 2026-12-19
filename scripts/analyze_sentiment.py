"""Inspect where the sentiment classifier errs on the test set.

Prints misclassification rate, a per-class classification report, and sample
misclassified tweets grouped by confused pair (e.g. "Negative -> Neutral").
Requires the ``notebooks`` group (pandas, scikit-learn); run with
``uv run --group notebooks python -m scripts.analyze_sentiment``.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report

from app.ai.sentiment.utils import preprocess_for_sentiment


BASE_DIR = Path(__file__).resolve().parents[1]

TEST_DATA = (
    BASE_DIR
    / "datasets"
    / "raw"
    / "sentiment_test.csv"
)

MODEL_DIR = BASE_DIR / "models" / "sentiment"

VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer_svc.joblib"
MODEL_PATH = MODEL_DIR / "sentiment_classifier_svc.joblib"


test_df = pd.read_csv(TEST_DATA)

vectorizer = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)

X_test = vectorizer.transform(
    test_df["text"].apply(preprocess_for_sentiment)
)

predictions = model.predict(X_test)

test_df["predicted_label"] = predictions
test_df["predicted_label_text"] = test_df["predicted_label"].map(
    {
        0: "negative",
        1: "neutral",
        2: "positive",
    }
)

misclassified = test_df[
    test_df["label"] != test_df["predicted_label"]
].copy()

print(f"Total test samples: {len(test_df)}")
print(f"Misclassified samples: {len(misclassified)}")

print("\nMisclassification rate:")
print(f"{len(misclassified) / len(test_df):.2%}")

print("\nClassification report:")
print(
    classification_report(
        test_df["label"],
        predictions,
        target_names=[
            "negative",
            "neutral",
            "positive",
        ],
    )
)

print("\nNegative → Neutral examples:")
print(
    misclassified[
        (misclassified["label"] == 0)
        & (misclassified["predicted_label"] == 1)
    ][
        ["text", "label_text", "predicted_label_text"]
    ].head(20).to_string(index=False)
)

print("\nPositive → Neutral examples:")
print(
    misclassified[
        (misclassified["label"] == 2)
        & (misclassified["predicted_label"] == 1)
    ][
        ["text", "label_text", "predicted_label_text"]
    ].head(20).to_string(index=False)
)

print("\nNeutral → Negative examples:")
print(
    misclassified[
        (misclassified["label"] == 1)
        & (misclassified["predicted_label"] == 0)
    ][
        ["text", "label_text", "predicted_label_text"]
    ].head(10).to_string(index=False)
)

print("\nNeutral → Positive examples:")
print(
    misclassified[
        (misclassified["label"] == 1)
        & (misclassified["predicted_label"] == 2)
    ][
        ["text", "label_text", "predicted_label_text"]
    ].head(10).to_string(index=False)
)