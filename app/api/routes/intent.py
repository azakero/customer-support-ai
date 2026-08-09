from fastapi import APIRouter
from app.ai.intent.predict import predict_intent
from app.schemas.intent import (
    IntentRequest,
    IntentResponse,
)

router = APIRouter(prefix="/intent", tags=["Intent"])

@router.post(
    "/predict",
    response_model=IntentResponse,
)
def predict(request: IntentRequest):
    return predict_intent(
        request.customer_message,
        request.model.value
    )