from transformers import pipeline
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = BASE_DIR / "models" / "priority"
MODEL_NAME = "typeform/distilbert-base-uncased-mnli"

# ---------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------

logistic_priority_model = joblib.load(
    MODEL_DIR / "priority_classifier_logistic.joblib"
)

logistic_tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_logistic.joblib"
)


# ---------------------------------------------------------
# LinearSVC
# ---------------------------------------------------------

svc_priority_model = joblib.load(
    MODEL_DIR / "priority_classifier_svc.joblib"
)

svc_tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_svc.joblib"
)