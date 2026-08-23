from enum import Enum
from pydantic import BaseModel


class IntentModel(str, Enum):
    LOGISTIC    = "logistic"
    SVC         = "svc"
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