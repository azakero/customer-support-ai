from functools import lru_cache
from pathlib import Path

import joblib

from app.ai.errors import ModelUnavailableError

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

@lru_cache(maxsize=1)
def get_intent_pipeline():
    """Load the transformer lazily on first use.

    Loading this pipeline at import time adds ~1 minute to API startup,
    which is wasteful for requests that use the TF-IDF models. The deployed
    image excludes PyTorch, so this raises a clear error instead of an
    ImportError traceback.
    """
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise ModelUnavailableError(
            "Transformer models are not installed in this deployment. "
            "Use intent_model='svc' or 'logistic'. To run them locally, "
            "install the notebooks group: uv sync --group notebooks."
        ) from exc

    return pipeline(
        "text-classification",
        model=MODEL_NAME,
    )