"""Load and cache the saved sentiment models and TF-IDF vectorizers.

The scikit-learn files are loaded once at import; the optional Hugging Face
RoBERTa pipeline loads lazily on first use and raises a friendly
``ModelUnavailableError`` when PyTorch/transformers are not installed.
"""

from functools import lru_cache
from pathlib import Path

import joblib

from app.ai.errors import ModelUnavailableError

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
    """Load the transformer lazily on first use.

    Example: ``get_sentiment_pipeline()("I love it", top_k=3)`` ->
    ``[{"label": "positive", "score": 0.97}, ...]``.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ModelUnavailableError(
            "Transformer models are not installed in this deployment. "
            "Use sentiment_model='svc' or 'logistic'. To run them locally, "
            "install the notebooks group: uv sync --group notebooks."
        ) from exc

    return pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
    )