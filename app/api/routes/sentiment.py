from fastapi import APIRouter
from app.ai.sentiment.predict import predict_sentiment
from app.schemas.sentiment import (SentimentRequest, SentimentResponse)

router = APIRouter(prefix="/sentiment", tags=["Sentiment"])

@router.post("/predict", response_model=SentimentResponse)
def predict(request: SentimentRequest):
    """Classify one message as negative, neutral, or positive.

    Example body: ``{"text": "I love this app, thank you!", "model": "svc"}``.
    Example response: ``{"model": "svc", "sentiment": "positive",
    "confidence": 0.96, "top_predictions": [{"sentiment": "positive",
    "confidence": 0.96}, ...]}``.
    """
    return predict_sentiment(
        request.text,
        request.model.value
    )