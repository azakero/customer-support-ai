from enum import Enum
from pydantic import BaseModel

from app.core.config import settings


class Sentiments(str, Enum):
    NEGATIVE    = 'negative'
    NEUTRAL     = 'neutral'
    POSITIVE    = 'positive'


class SentimentModel(str, Enum):
    LOGISTIC    = "logistic"
    SVC         = "svc"
    if settings.transformer_models_enabled:
        TRANSFORMER = 'transformer'


class SentimentRequest(BaseModel):
    text    : str
    model   : SentimentModel = SentimentModel.SVC


class SentimentPrediction(BaseModel):
    sentiment   : Sentiments
    confidence  : float


class SentimentResponse(BaseModel):
    model           : SentimentModel
    sentiment       : Sentiments
    confidence      : float
    top_predictions : list[SentimentPrediction]