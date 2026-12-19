"""Train and evaluate the priority classifier (TF-IDF + calibrated LinearSVC).

Run from the project root: ``uv run python -m app.ai.priority.train``.
Reads ``datasets/processed/priority_train.csv`` and ``priority_test.csv``
(labels low/medium/high), prints evaluation metrics, then overwrites
``models/priority/priority_classifier_svc.joblib`` and its TF-IDF vectorizer.
Priority labels are weakly supervised (derived from rule keywords + intent),
so the very high accuracy mostly reflects that simple label definition.
"""

import joblib
import pandas as pd
from pathlib import Path

# Converts text into numerical TF-IDF features.
from sklearn.feature_extraction.text import TfidfVectorizer

# Machine Learning algorithm used for intent classification.
# from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# Evaluation metrics.
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

# Intent preprocessing pipeline
from app.ai.priority.utils import preprocess_for_priority


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

# Project root directory.
BASE_DIR = Path(__file__).resolve().parents[3]

# Dataset locations.
TRAIN_DATA = BASE_DIR / "datasets" / "processed" / "priority_train.csv"
TEST_DATA = BASE_DIR / "datasets" / "processed" / "priority_test.csv"

# Directory where trained models will be saved.
MODEL_DIR = BASE_DIR / "models" / "priority"
MODEL_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------
# Load datasets
# ---------------------------------------------------------------------

train_df = pd.read_csv(TRAIN_DATA)
test_df = pd.read_csv(TEST_DATA)

train_df["processed_text"] = train_df["text"].apply(preprocess_for_priority)
test_df["processed_text"] = test_df["text"].apply(preprocess_for_priority)

# ---------------------------------------------------------------------
# Split features (X) and labels (y)
# ---------------------------------------------------------------------

# X = input text
X_train = train_df["processed_text"]
X_test  = test_df["processed_text"]

# y = correct intent labels
y_train = train_df["priority"]
y_test  = test_df["priority"]


# ---------------------------------------------------------------------
# TF-IDF Vectorization
# ---------------------------------------------------------------------

vectorizer = TfidfVectorizer(
    # Text is already lowercased during preprocessing.
    lowercase=False,

    # Keep only the 10,000 most useful features.
    max_features=10000,

    # Learn both:
    #   single words  -> "card"
    #   word pairs    -> "lost card"
    ngram_range=(1, 2),

    # Ignore words appearing in only one document.
    # These are usually noise.
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
)

# Learn the vocabulary from the training data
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

# Learn the relationship between TF-IDF features and intent labels.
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
print(classification_report(y_test, predictions))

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
#     MODEL_DIR / "priority_classifier_logistic.joblib",
# )

# Save the TF-IDF vocabulary.
# This MUST be reused during prediction.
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
    MODEL_DIR / "priority_classifier_svc.joblib",
)

# Save the TF-IDF vocabulary.
joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer_svc.joblib",
)