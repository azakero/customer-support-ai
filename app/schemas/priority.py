from enum import Enum
from pydantic import BaseModel


class Priority(str, Enum):
    """The three priority labels returned by the classifier."""
    LOW     = 'low'
    MEDIUM  = 'medium'
    HIGH    = 'high'


class PriorityModel(str, Enum):
    """Supported priority backends (there is no transformer option)."""
    LOGISTIC    = 'logistic'
    SVC         = 'svc'


class PriorityRequest(BaseModel):
    """Request body for ``POST /priority/predict``.

    Example: ``{"text": "Someone stole my card", "model": "svc"}``.
    """
    text    : str
    model   : PriorityModel = PriorityModel.SVC


class PriorityPrediction(BaseModel):
    """One ranked priority alternative, e.g. ``{"priority": "high",
    "confidence": 0.99}``."""
    priority    : Priority
    confidence  : float


class PriorityResponse(BaseModel):
    """Response for ``POST /priority/predict`` with top-3 alternatives.

    Example: ``{"model": "svc", "priority": "high", "confidence": 0.99,
    "top_predictions": [{"priority": "high", "confidence": 0.99}, ...]}``.
    """
    model           : PriorityModel
    priority        : Priority
    confidence      : float
    top_predictions : list[PriorityPrediction]