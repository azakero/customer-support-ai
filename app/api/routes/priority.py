from fastapi import APIRouter
from app.ai.priority.predict import predict_priority
from app.schemas.priority import (PriorityRequest, PriorityResponse)

router = APIRouter(prefix="/priority", tags=["Priority"])

@router.post("/predict", response_model=PriorityResponse)
def predict(request: PriorityRequest):
    """Classify one message as low, medium, or high priority.

    Example body: ``{"text": "Someone stole my card", "model": "svc"}``.
    Example response: ``{"model": "svc", "priority": "high", "confidence":
    0.52, "top_predictions": [{"priority": "high", "confidence": 0.52},
    {"priority": "medium", "confidence": 0.48}]}``.
    """
    return predict_priority(
        request.text,
        request.model.value
    )