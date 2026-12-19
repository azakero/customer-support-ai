from fastapi import APIRouter
from app.ai.intent.predict import predict_intent
from app.schemas.intent import (IntentRequest, IntentResponse)

router = APIRouter(prefix="/intent", tags=["Intent"])

@router.post("/predict", response_model=IntentResponse)
def predict(request: IntentRequest):
    """Classify one message into a BANKING77 intent.

    Example body: ``{"customer_message": "My card was stolen", "model": "svc"}``.
    Example response: ``{"model": "svc", "intent": "lost_or_stolen_card",
    "confidence": 0.64, "top_predictions": [{"intent": "...", "confidence": ...}]}``.
    """
    return predict_intent(
        request.customer_message,
        request.model.value
    )