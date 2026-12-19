from enum import Enum
from pydantic import BaseModel

from app.core.config import settings


class Sentiments(str, Enum):
    """The three sentiment labels returned by the classifier."""
    NEGATIVE    = 'negative'
    NEUTRAL     = 'neutral'
    POSITIVE    = 'positive'


class SentimentModel(str, Enum):
    """Supported sentiment backends (``transformer`` is local-only)."""
    LOGISTIC    = "logistic"
    SVC         = "svc"
    if settings.transformer_models_enabled:
        TRANSFORMER = 'transformer'


class SentimentRequest(BaseModel):
    """Request body for ``POST /sentiment/predict``.

    Example: ``{"text": "I love this app, thank you!", "model": "svc"}``.
    """
    text    : str
    model   : SentimentModel = SentimentModel.SVC


class SentimentPrediction(BaseModel):
    """One ranked sentiment alternative, e.g. ``{"sentiment": "positive",
    "confidence": 0.96}``."""
    sentiment   : Sentiments
    confidence  : float


class SentimentResponse(BaseModel):
    """Response for ``POST /sentiment/predict`` with top-3 alternatives.

    Example: ``{"model": "svc", "sentiment": "positive", "confidence": 0.96,
    "top_predictions": [{"sentiment": "positive", "confidence": 0.96}, ...]}``.
    """
    model           : SentimentModel
    sentiment       : Sentiments
    confidence      : float
    top_predictions : list[SentimentPrediction]