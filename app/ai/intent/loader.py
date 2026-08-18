from transformers import pipeline
from pathlib import Path
import joblib

BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = BASE_DIR / "models" / "intent"
MODEL_NAME = "khaze0911/banking77-distilbert"

# ---------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------

logistic_intent_model = joblib.load(
    MODEL_DIR / "intent_classifier_logistic.joblib"
)

logistic_tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_logistic.joblib"
)


# ---------------------------------------------------------
# LinearSVC
# ---------------------------------------------------------

svc_intent_model = joblib.load(
    MODEL_DIR / "intent_classifier_svc.joblib"
)

svc_tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_svc.joblib"
)


# ---------------------------------------------------------
# Pretrained Transformer
# ---------------------------------------------------------

intent_pipeline = pipeline(
    "text-classification",
    model=MODEL_NAME,
)