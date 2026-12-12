from functools import lru_cache
from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parents[3]
MODEL_DIR = BASE_DIR / "models" / "sentiment"
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# ---------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------

logistic_sentiment_model = joblib.load(
    MODEL_DIR / "sentiment_classifier_logistic.joblib"
)

logistic_tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_logistic.joblib"
)


# ---------------------------------------------------------
# LinearSVC
# ---------------------------------------------------------

svc_sentiment_model = joblib.load(
    MODEL_DIR / "sentiment_classifier_svc.joblib"
)

svc_tfidf_vectorizer = joblib.load(
    MODEL_DIR / "tfidf_vectorizer_svc.joblib"
)


# ---------------------------------------------------------
# Pretrained Transformer
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def get_sentiment_pipeline():
    """Load the transformer lazily on first use."""
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
    )