"""Train and evaluate the sentiment classifier (TF-IDF + calibrated LinearSVC).

Run from the project root: ``uv run python -m app.ai.sentiment.train``.
Reads ``datasets/raw/sentiment_train.csv`` and ``sentiment_test.csv`` (labels
0=negative, 1=neutral, 2=positive), prints evaluation metrics, then overwrites
``models/sentiment/sentiment_classifier_svc.joblib`` and its TF-IDF vectorizer.
"""

import joblib
import pandas as pd
from pathlib import Path

# Converts text into numerical TF-IDF features.
from sklearn.feature_extraction.text import TfidfVectorizer

# Machine Learning algorithm used for sentiment classification.
# from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# Evaluation metrics.
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

# Sentiment preprocessing pipeline.
from app.ai.sentiment.utils import preprocess_for_sentiment


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

# Project root directory.
BASE_DIR = Path(__file__).resolve().parents[3]

# Dataset locations.
TRAIN_DATA = BASE_DIR / "datasets" / "raw" / "sentiment_train.csv"
TEST_DATA = BASE_DIR / "datasets" / "raw" / "sentiment_test.csv"

# Directory where trained models will be saved.
MODEL_DIR = BASE_DIR / "models" / "sentiment"
MODEL_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------
# Load datasets
# ---------------------------------------------------------------------

train_df = pd.read_csv(TRAIN_DATA)
test_df = pd.read_csv(TEST_DATA)

# Apply preprocessing to every sentence.
train_df["processed_text"] = train_df["text"].apply(preprocess_for_sentiment)
test_df["processed_text"] = test_df["text"].apply(preprocess_for_sentiment)


# ---------------------------------------------------------------------
# Split features (X) and labels (y)
# ---------------------------------------------------------------------

X_train = train_df["processed_text"]
X_test = test_df["processed_text"]

y_train = train_df["label"]
y_test = test_df["label"]


# ---------------------------------------------------------------------
# TF-IDF Vectorization
# ---------------------------------------------------------------------

vectorizer = TfidfVectorizer(
    # Text is already lowercased during preprocessing.
    lowercase=False,

    # Learn both:
    #   single words -> "love"
    #   word pairs    -> "very good"
    ngram_range=(1, 2),

    # Ignore words appearing in only one document.
    min_df=2,

    # Ignore extremely common terms.
    max_df=0.95,

    # Scale term frequency logarithmically.
    sublinear_tf=True,
)


# Learn vocabulary from training data.
# and convert it into numerical vectors.
X_train_vectorized = vectorizer.fit_transform(X_train)

# Convert test data using the SAME vocabulary.
# Never fit again on the test set.
X_test_vectorized = vectorizer.transform(X_test)


# ---------------------------------------------------------------------
# Train the classifier
# ---------------------------------------------------------------------

# LOGISTIC REGRESSION
# classifier = LogisticRegression(
#     # Allow more optimization iterations to ensure convergence.
#     max_iter=1000,

#     # Makes training reproducible.
#     random_state=42,
# )

# LINEAR SVC
base_classifier = LinearSVC(
    random_state=42,
)

classifier = CalibratedClassifierCV(
    base_classifier,
    cv=5,
)

# Learn the relationship between TF-IDF features and sentiment labels.
classifier.fit(X_train_vectorized, y_train)


# ---------------------------------------------------------------------
# Make predictions
# ---------------------------------------------------------------------

predictions = classifier.predict(X_test_vectorized)


# ---------------------------------------------------------------------
# Evaluate the model
# ---------------------------------------------------------------------

# Overall percentage of correct predictions.
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")

# Precision, recall, and F1-score for every intent.
print(classification_report(y_test, predictions, target_names=[
    "negative",
    "neutral",
    "positive",
]))

# Matrix showing which intents are confused with others.
print(confusion_matrix(y_test, predictions))

# F1 Score
macro_f1 = f1_score(y_test, predictions, average="macro")

print(f"Macro F1: {macro_f1:.4f}")


# ---------------------------------------------------------------------
# Save trained model and vectorizer - LogisticRegression
# ---------------------------------------------------------------------

# Save the trained Logistic Regression model.
# joblib.dump(
#     classifier,
#     MODEL_DIR / "sentiment_classifier_logistic.joblib",
# )

# Save the TF-IDF vocabulary.
# joblib.dump(
#     vectorizer,
#     MODEL_DIR / "tfidf_vectorizer_logistic.joblib",
# )

# ---------------------------------------------------------------------
# Save trained model and vectorizer - SVC
# ---------------------------------------------------------------------

# Save the trained Calibrated SVC model.
joblib.dump(
    classifier,
    MODEL_DIR / "sentiment_classifier_svc.joblib",
)

# Save the TF-IDF vocabulary.
joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer_svc.joblib",
)