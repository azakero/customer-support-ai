from enum import Enum
from pydantic import BaseModel

from app.core.config import settings


class IntentModel(str, Enum):
    LOGISTIC    = "logistic"
    SVC         = "svc"
    if settings.transformer_models_enabled:
        TRANSFORMER = 'transformer'


class IntentRequest(BaseModel):
    customer_message    : str
    model               : IntentModel = IntentModel.SVC


class IntentPrediction(BaseModel):
    intent      : str
    confidence  : float


class IntentResponse(BaseModel):
    model           : IntentModel
    intent          : str
    confidence      : float
    top_predictions : list[IntentPrediction]