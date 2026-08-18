from fastapi import APIRouter
from app.ai.sentiment.predict import predict_sentiment
from app.schemas.sentiment import (
    SentimentRequest,
    SentimentResponse,
)

router = APIRouter(prefix="/sentiment", tags=["Sentiment"])

@router.post("/predict", response_model=SentimentResponse)
def predict(request: SentimentRequest):
    return predict_sentiment(
        request.text,
        request.model.value
    )