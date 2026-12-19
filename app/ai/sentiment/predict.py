"""Run sentiment classification with a selected model (svc, logistic, transformer)."""

import numpy as np
from app.ai.sentiment.loader import (
    logistic_sentiment_model,
    logistic_tfidf_vectorizer,
    svc_sentiment_model,
    svc_tfidf_vectorizer,
    get_sentiment_pipeline,
)

from app.ai.sentiment.utils import preprocess_for_sentiment

SUPPORTED_MODELS = {
    "logistic", 
    "svc", 
    "transformer"
}

LABEL_TO_SENTIMENT = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

def predict_sentiment(text: str, model: str = "svc") -> dict:
    """
    Predict the user's sentiment.

    Args:
        text: User's raw input.
        model: Model to use ("logistic", "svc", or "transformer").

    Returns:
        Dictionary containing the model, predicted sentiment,
        confidence, and top 3 predictions.

    Example: ``predict_sentiment("I love this app, thank you!", model="svc")``
    -> ``{"model": "svc", "sentiment": "positive", "confidence": 0.96,
    "top_predictions": [{"sentiment": "positive", "confidence": 0.96},
    {"sentiment": "neutral", "confidence": 0.03}, ...]}``.
    """

    if model not in SUPPORTED_MODELS:
        raise ValueError(
            "Invalid model. Choose 'logistic', 'svc', or 'transformer'."
        )

    # ---------------------------------------------------------
    # Transformer
    # ---------------------------------------------------------

    if model == "transformer":
        results = get_sentiment_pipeline()(
            text,
            top_k=3,
            truncation=True,
        )

        predicted = results[0]

        top_predictions = [
            {
                "sentiment"     : result["label"],
                "confidence"    : float(result["score"]),
            }
            for result in results
        ]

        return {
            "model"             : model,
            "sentiment"         : predicted["label"].lower(),
            "confidence"        : float(predicted["score"]),
            "top_predictions"   : top_predictions,
        }


    # ---------------------------------------------------------
    # Logistic Regression / SVC
    # ---------------------------------------------------------

    models = {
        "logistic": (
            logistic_sentiment_model,
            logistic_tfidf_vectorizer,
        ),
        "svc": (
            svc_sentiment_model,
            svc_tfidf_vectorizer,
        ),
    }

    sentiment_model, tfidf_vectorizer = models[model]

    # ---------------------------------------------------------
    # Preprocess text
    # ---------------------------------------------------------

    processed = preprocess_for_sentiment(text)

    # ---------------------------------------------------------
    # Convert text to TF-IDF
    # ---------------------------------------------------------

    vector = tfidf_vectorizer.transform([processed])

    # ---------------------------------------------------------
    # Get probabilities
    # ---------------------------------------------------------

    probabilities = sentiment_model.predict_proba(vector)[0]

    # ---------------------------------------------------------
    # Find predicted sentiment
    # ---------------------------------------------------------

    predicted_index = np.argmax(probabilities)

    predicted_label = int(sentiment_model.classes_[predicted_index])

    predicted_sentiment = LABEL_TO_SENTIMENT[predicted_label]

    confidence = float(probabilities[predicted_index])

    # ---------------------------------------------------------
    # Get top 3 predictions
    # ---------------------------------------------------------

    top3_indices = probabilities.argsort()[-3:][::-1]

    top_predictions = [
        {
            "sentiment"     : LABEL_TO_SENTIMENT[
                int(sentiment_model.classes_[i])
            ],
            "confidence"    : float(probabilities[i]),
        }
        for i in top3_indices
    ]

    # ---------------------------------------------------------
    # Return result
    # ---------------------------------------------------------
    return {
        "model"             : model,
        "sentiment"         : predicted_sentiment,
        "confidence"        : confidence,
        "top_predictions"   : top_predictions,
    }
