from fastapi import APIRouter
from app.ai.priority.predict import predict_priority
from app.schemas.priority import (PriorityRequest, PriorityResponse)

router = APIRouter(prefix="/priority", tags=["Priority"])

@router.post("/predict", response_model=PriorityResponse)
def predict(request: PriorityRequest):
    return predict_priority(
        request.text,
        request.model.value
    )