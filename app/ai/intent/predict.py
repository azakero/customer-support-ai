import numpy as np

from app.ai.intent.loader import (
    logistic_intent_model,
    logistic_tfidf_vectorizer,
    svc_intent_model,
    svc_tfidf_vectorizer,
)

from app.ai.intent.utils import preprocess_for_intent


def predict_intent(text: str, model: str = 'svc'):
    """
    Predict the user's intent.

    Args:
        text: Customer's raw input.
        model: Model to use ("logistic" or "svc").

    Returns:
        Dictionary containing the model, predicted intent,
        confidence, and top 3 predictions.
    """

    # ---------------------------------------------------------
    # Select model and vectorizer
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

    if model not in models:
        raise ValueError(
            "Invalid model. Choose 'logistic' or 'svc'."
        )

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
        "model": model,
        "intent": predicted_intent,
        "confidence": confidence,
        "top_predictions": top_predictions,
    }