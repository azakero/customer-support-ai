from enum import Enum
from pydantic import BaseModel

from app.core.config import settings


class IntentModel(str, Enum):
    """Supported intent prediction backends (``transformer`` is local-only)."""
    LOGISTIC    = "logistic"
    SVC         = "svc"
    if settings.transformer_models_enabled:
        TRANSFORMER = 'transformer'


class IntentRequest(BaseModel):
    """Request body for ``POST /intent/predict``.

    Example: ``{"customer_message": "My card was stolen", "model": "svc"}``.
    """
    customer_message    : str
    model               : IntentModel = IntentModel.SVC


class IntentPrediction(BaseModel):
    """One ranked intent alternative, e.g. ``{"intent": "lost_or_stolen_card",
    "confidence": 0.64}``."""
    intent      : str
    confidence  : float


class IntentResponse(BaseModel):
    """Response for ``POST /intent/predict`` with top-3 alternatives.

    Example: ``{"model": "svc", "intent": "lost_or_stolen_card", "confidence":
    0.64, "top_predictions": [{"intent": "lost_or_stolen_card", "confidence":
    0.64}, ...]}``.
    """
    model           : IntentModel
    intent          : str
    confidence      : float
    top_predictions : list[IntentPrediction]