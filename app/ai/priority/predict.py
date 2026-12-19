"""Run priority classification (low, medium, high) with svc or logistic."""

import numpy as np

from app.ai.priority.loader import (
    logistic_priority_model,
    logistic_tfidf_vectorizer,
    svc_priority_model,
    svc_tfidf_vectorizer,
)

from app.ai.priority.utils import preprocess_for_priority

SUPPORTED_MODELS = {
    "logistic",
    "svc",
}

MODELS = {
    "logistic": (
        logistic_priority_model,
        logistic_tfidf_vectorizer,
    ),
    "svc": (
        svc_priority_model,
        svc_tfidf_vectorizer,
    ),
}

def predict_priority(text: str, model: str = "svc") -> dict:
    """
    Predict the user's priority.

    Args:
        text: Customer's raw input.
        model: Model to use ("logistic" or "svc").

    Returns:
        Dictionary containing the model, predicted priority,
        confidence, and top 3 predictions.

    Example: ``predict_priority("Someone stole my card", model="svc")`` ->
    ``{"model": "svc", "priority": "high", "confidence": 0.99,
    "top_predictions": [{"priority": "high", "confidence": 0.99},
    {"priority": "medium", "confidence": 0.01}, ...]}``.
    """

    # ---------------------------------------------------------
    # Validate model
    # ---------------------------------------------------------

    if model not in SUPPORTED_MODELS:
        raise ValueError(
            "Invalid model. Choose 'logistic' or 'svc'."
        )

    # ---------------------------------------------------------
    # Select model and vectorizer
    # ---------------------------------------------------------

    priority_model, tfidf_vectorizer = MODELS[model]

    # ---------------------------------------------------------
    # Preprocess text
    # ---------------------------------------------------------

    processed = preprocess_for_priority(text)

    # ---------------------------------------------------------
    # Convert text to TF-IDF
    # ---------------------------------------------------------

    vector = tfidf_vectorizer.transform(
        [processed]
    )

    # ---------------------------------------------------------
    # Get probabilities
    # ---------------------------------------------------------

    probabilities = priority_model.predict_proba(
        vector
    )[0]

    # ---------------------------------------------------------
    # Find predicted priority
    # ---------------------------------------------------------

    predicted_index = np.argmax(probabilities)

    predicted_priority = str(
        priority_model.classes_[predicted_index]
    )

    confidence = float(
        probabilities[predicted_index]
    )

    # ---------------------------------------------------------
    # Get top 3 predictions
    # ---------------------------------------------------------

    top3_indices = probabilities.argsort()[-3:][::-1]

    top_predictions = [
        {
            "priority": str(
                priority_model.classes_[i]
            ),
            "confidence": float(
                probabilities[i]
            ),
        }
        for i in top3_indices
    ]

    # ---------------------------------------------------------
    # Return result
    # ---------------------------------------------------------

    return {
        "model"             : model,
        "priority"          : predicted_priority,
        "confidence"        : confidence,
        "top_predictions"   : top_predictions,
    }