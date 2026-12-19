"""Run intent classification with a selected model (svc, logistic, transformer)."""

import numpy as np
from app.ai.intent.loader import (
    logistic_intent_model,
    logistic_tfidf_vectorizer,
    svc_intent_model,
    svc_tfidf_vectorizer,
    get_intent_pipeline,
)

from app.ai.intent.utils import preprocess_for_intent

SUPPORTED_MODELS = {"logistic", "svc", "transformer"}

def predict_intent(text: str, model: str = "svc") -> dict:
    """
    Predict the user's intent.

    Args:
        text: Customer's raw input.
        model: Model to use ("logistic", "svc", or "transformer").

    Returns:
        Dictionary containing the model, predicted intent,
        confidence, and top 3 predictions.

    Example: ``predict_intent("My card was stolen yesterday", model="svc")``
    -> ``{"model": "svc", "intent": "lost_or_stolen_card", "confidence":
    0.64, "top_predictions": [{"intent": "lost_or_stolen_card", "confidence":
    0.64}, {"intent": "lost_or_stolen_phone", "confidence": 0.27}, ...]}``.
    """

    if model not in SUPPORTED_MODELS:
        raise ValueError(
            "Invalid model. Choose 'logistic', 'svc', or 'transformer'."
        )

    # ---------------------------------------------------------
    # Transformer
    # ---------------------------------------------------------

    if model == "transformer":
        results = get_intent_pipeline()(
            text,
            top_k=3,
            truncation=True,
        )

        predicted = results[0]

        top_predictions = [
            {
                "intent": result["label"],
                "confidence": float(result["score"]),
            }
            for result in results
        ]

        return {
            "model": model,
            "intent": predicted["label"],
            "confidence": float(predicted["score"]),
            "top_predictions": top_predictions,
        }

    # ---------------------------------------------------------
    # Logistic Regression / SVC
    # ---------------------------------------------------------

    models = {
        "logistic": (
            logistic_intent_model,
            logistic_tfidf_vectorizer,
        ),
        "svc": (
            svc_intent_model,
            svc_tfidf_vectorizer,
        ),
    }

    intent_model, tfidf_vectorizer = models[model]

    # ---------------------------------------------------------
    # Preprocess text
    # ---------------------------------------------------------

    processed = preprocess_for_intent(text)

    # ---------------------------------------------------------
    # Convert text to TF-IDF
    # ---------------------------------------------------------

    vector = tfidf_vectorizer.transform([processed])

    # ---------------------------------------------------------
    # Get probabilities
    # ---------------------------------------------------------

    probabilities = intent_model.predict_proba(vector)[0]

    # ---------------------------------------------------------
    # Find predicted intent
    # ---------------------------------------------------------

    predicted_index = np.argmax(probabilities)

    predicted_intent = intent_model.classes_[predicted_index]

    confidence = float(probabilities[predicted_index])

    # ---------------------------------------------------------
    # Get top 3 predictions
    # ---------------------------------------------------------

    top3_indices = probabilities.argsort()[-3:][::-1]

    top_predictions = [
        {
            "intent": intent_model.classes_[i],
            "confidence": float(probabilities[i]),
        }
        for i in top3_indices
    ]

    # ---------------------------------------------------------
    # Return result
    # ---------------------------------------------------------

    return {
        "model"             : model,
        "intent"            : predicted_intent,
        "confidence"        : confidence,
        "top_predictions"   : top_predictions,
    }
