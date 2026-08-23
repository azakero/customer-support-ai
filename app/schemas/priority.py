from enum import Enum
from pydantic import BaseModel


class Priority(str, Enum):
    LOW     = 'low'
    MEDIUM  = 'medium'
    HIGH    = 'high'


class PriorityModel(str, Enum):
    LOGISTIC    = 'logistic'
    SVC         = 'svc'


class PriorityRequest(BaseModel):
    text    : str
    model   : PriorityModel = PriorityModel.SVC


class PriorityPrediction(BaseModel):
    priority    : Priority
    confidence  : float


class PriorityResponse(BaseModel):
    model           : PriorityModel
    priority        : Priority
    confidence      : float
    top_predictions : list[PriorityPrediction]