"""API tests for the standalone prediction endpoints."""

import pytest

from app.ai.errors import ModelUnavailableError


def test_intent_prediction(client, make_prediction, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.intent.predict_intent",
        lambda text, model: make_prediction("intent", "lost_or_stolen_card", model=model),
    )

    response = client.post(
        "/intent/predict",
        json={"customer_message": "I lost my card", "model": "svc"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "svc"
    assert body["intent"] == "lost_or_stolen_card"
    assert body["confidence"] == 0.9
    assert body["top_predictions"][0]["intent"] == "lost_or_stolen_card"


def test_sentiment_prediction(client, make_prediction, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.sentiment.predict_sentiment",
        lambda text, model: make_prediction("sentiment", "negative", model=model),
    )

    response = client.post(
        "/sentiment/predict",
        json={"text": "This is terrible", "model": "logistic"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "logistic"
    assert body["sentiment"] == "negative"


def test_priority_prediction(client, make_prediction, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.priority.predict_priority",
        lambda text, model: make_prediction("priority", "high", model=model),
    )

    response = client.post(
        "/priority/predict",
        json={"text": "My account was hacked", "model": "svc"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["priority"] == "high"


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/intent/predict", {"customer_message": "I lost my card", "model": "unknown"}),
        ("/sentiment/predict", {"text": "I lost my card", "model": "unknown"}),
        ("/priority/predict", {"text": "I lost my card", "model": "transformer"}),
    ],
)
def test_prediction_rejects_unsupported_models(client, path, payload):
    response = client.post(path, json=payload)

    assert response.status_code == 422


def test_unavailable_transformer_model_returns_503(client, monkeypatch):
    def unavailable(text, model):
        raise ModelUnavailableError("Transformer models are not installed")

    monkeypatch.setattr("app.api.routes.intent.predict_intent", unavailable)

    response = client.post(
        "/intent/predict",
        json={"customer_message": "I lost my card", "model": "transformer"},
    )

    assert response.status_code == 503
    assert "not installed" in response.json()["detail"]


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/intent/predict", {}),
        ("/sentiment/predict", {}),
        ("/priority/predict", {}),
    ],
)
def test_prediction_requires_text(client, path, payload):
    response = client.post(path, json=payload)

    assert response.status_code == 422
